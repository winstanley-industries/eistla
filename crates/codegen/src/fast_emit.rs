//! Arena-backed, zero-`Drop`, unboxed TLA+-to-Rust code generator producing
//! the [`eistla_runtime::FastSpecEvaluator`] implementation alongside [`crate::emit`].
//!
//! Design goals:
//! - Zero `Arc`/`Vec`/`Value` heap churn in hot BFS state exploration: values are 16-byte
//!   [`eistla_ir::AVal`] handles backed by [`eistla_ir::Bump`] arenas.
//! - Direct unpacked first-order operator calls (`fast_op_<id>_<name>`) taking register
//!   `AVal<'a>` arguments, avoiding `Vec`/`FastVal` wrapper slices on every call.
//! - Zero-duplication lazy `LET` helpers via stack `Cell<Option<AVal<'a>>>` and
//!   [`FastVal::Thunk`] captures.
//! - Compiler optimizations driven by [`crate::opt::SpecAnalysis`]: O(1) static record
//!   `ShapeId`s, per-state `StateCache` `memo0`/`memo1`/`memo2`, tail & accumulation loop
//!   recompilation (`RecLoopKind`), singleton `CHOOSE`, O(|S|) `ArgExtremum`, inline bitset
//!   `SmallSetConst`, native `IntRange` loops, dense `FuncCtor` construction, inline
//!   `SelectSeq`/`SortSeq`, lazy-once LICM, and straight-line `FastActSolver` with u128
//!   mask rollback.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use eistla_ir::{
    BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CompiledSpec, ExceptStep, HirExpr,
    LocalId, LocalOpDef, OpBody, OpDef, OpId, OpLevel, Span, StrId, UnaryOp, VarId,
};

use crate::opt::{
    ArgExtremum, Memo0SlotDep, MemoProj, PureFuncKey, RecLoopKind, SingletonChoose, SmallSetConst,
    SpecAnalysis, expr_can_div_mod_or_side_fx, expr_can_fail_or_side_fx,
    extract_pure_func_key_with_spec, find_licm_hoists,
    forall_domain_prime_lhs_false_when_unchanged, try_argmax_choose_with_spec, try_const_small_set,
    try_domain_func_ctor, try_filtered_domain_func_ctor, try_func_with, try_func_without,
    try_singleton_choose, visit_expr_children,
};

const NUM_CGU_MODS: usize = 16;

/// Generates static tables, fast operators, fast action solvers, and `impl FastSpecEvaluator`
/// for `struct_name` directly into `out`.
pub fn emit_fast_evaluator(
    out: &mut String,
    spec: &CompiledSpec,
    struct_name: &str,
    analysis: &SpecAnalysis<'_>,
) {
    let mut e = FastEmitter::new(spec, struct_name, analysis);
    e.collect_closures();
    e.emit_static_tables();
    e.emit_prelude();
    e.emit_fast_ops();
    e.emit_fast_actions();
    e.emit_box_compiled_props();
    e.emit_lazy_ops_and_closures();
    e.emit_dispatch_op_chunks();
    e.flush_cgu_modules();
    e.emit_fast_closure_dispatch();
    e.emit_dispatch_and_trait();
    out.push_str(&e.out);
}

#[cfg(test)]
pub(crate) fn let_sibling_group_end_for_test(defs: &[LocalOpDef]) -> Option<usize> {
    FastEmitter::let_sibling_group_end(defs)
}

#[derive(Clone)]
struct OwnedClosure<'a> {
    params: Vec<LocalId>,
    body: &'a HirExpr,
    captured: Vec<LocalId>,
    self_local: Option<LocalId>,
    sibling_closures: Vec<(LocalId, usize)>,
    span: Span,
    is_thunk: bool,
}

struct FastEmitter<'a> {
    spec: &'a CompiledSpec,
    struct_name: &'a str,
    analysis: &'a SpecAnalysis<'a>,
    out: String,
    cgu_outs: [String; NUM_CGU_MODS],
    let_helper_cgu: [String; NUM_CGU_MODS],
    tmp_seq: usize,
    lbl_seq: usize,
    let_helper_seq: usize,
    op_side_effect_or_overridable: Vec<bool>,
    op_static_side_effect: Vec<bool>,
    spec_has_observable_fx: bool,
    op_observable_fx_or_overridable: Vec<bool>,
    op_may_prime_param: Vec<bool>,
    op_has_huge_set_ctor: Vec<bool>,
    has_op_var_alias: bool,
    closures: Vec<OwnedClosure<'a>>,
    closure_by_ptr: HashMap<usize, usize>,
    used_closures: HashSet<usize>,
    closure_queue: Vec<usize>,
    used_lazy_fast_ops: HashSet<OpId>,
    lazy_op_queue: Vec<OpId>,
    collect_scope: Vec<LocalId>,
    box_action_targets: Vec<(u16, u16, String)>,
    box_inv_targets: Vec<(u16, u16, String)>,
    masked_inv_targets: Vec<(u16, String, String)>,
    in_enabled_act: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PrimeScope {
    PureFalse,
    PureTrue,
    PureParam,
    ActionFalse,
    ActionTrue,
}

const fn eval_mode_prime_scope(mode: EvalMode) -> Option<PrimeScope> {
    match mode {
        EvalMode::Pure { in_prime, .. } => {
            if in_prime.len() == 5 && in_prime.as_bytes()[0] == b'f' {
                Some(PrimeScope::PureFalse)
            } else if in_prime.len() == 4 && in_prime.as_bytes()[0] == b't' {
                Some(PrimeScope::PureTrue)
            } else if in_prime.len() == 8 && in_prime.as_bytes()[0] == b'i' {
                Some(PrimeScope::PureParam)
            } else {
                None
            }
        }
        EvalMode::Action { in_prime: false } => Some(PrimeScope::ActionFalse),
        EvalMode::Action { in_prime: true } => Some(PrimeScope::ActionTrue),
    }
}

#[derive(Clone)]
struct LocalEnv {
    bindings: HashMap<LocalId, LocalVarRepr>,
    closure_cids: HashMap<LocalId, usize>,
    hoists: HashMap<usize, (String, Vec<OpId>)>,
    memo0_hoists: HashMap<usize, (usize, OpId)>,
    order: Vec<LocalId>,
    func_entry_vals: HashMap<(PureFuncKey, PrimeScope, LocalId), String>,
}

#[derive(Clone)]
enum LocalVarRepr {
    AValExpr(String),
    LazyHelper {
        cell: String,
        helper_fn: String,
        captured_args: Vec<(String, String)>,
        memo_guard_in_pure: String,
        memo_guard_in_act: String,
        memo_flag: Option<String>,
        thunk_cid: usize,
        body_ptr: *const HirExpr,
        is_pure_total: bool,
    },
    FastValExpr(String),
}

impl LocalEnv {
    fn new() -> Self {
        Self {
            bindings: HashMap::new(),
            closure_cids: HashMap::new(),
            hoists: HashMap::new(),
            memo0_hoists: HashMap::new(),
            order: Vec::new(),
            func_entry_vals: HashMap::new(),
        }
    }

    fn invalidate_func_cache_for(&mut self, id: LocalId) {
        if self.func_entry_vals.is_empty() {
            return;
        }
        self.func_entry_vals
            .retain(|&(fkey, _, k_id), _| k_id != id && !pure_func_key_uses_local(fkey, id));
    }

    fn bind_aval(&mut self, id: LocalId, expr: String) {
        self.invalidate_func_cache_for(id);
        if !self.bindings.contains_key(&id) {
            self.order.push(id);
        }
        self.closure_cids.remove(&id);
        self.bindings.insert(id, LocalVarRepr::AValExpr(expr));
    }

    fn bind_fastval(&mut self, id: LocalId, expr: String) {
        self.invalidate_func_cache_for(id);
        if !self.bindings.contains_key(&id) {
            self.order.push(id);
        }
        self.closure_cids.remove(&id);
        self.bindings.insert(id, LocalVarRepr::FastValExpr(expr));
    }

    fn bind_closure_fastval(&mut self, id: LocalId, expr: String, cid: usize) {
        self.bind_fastval(id, expr);
        self.closure_cids.insert(id, cid);
    }

    fn bind_lazy(&mut self, id: LocalId, repr: LocalVarRepr) {
        self.invalidate_func_cache_for(id);
        if !self.bindings.contains_key(&id) {
            self.order.push(id);
        }
        self.closure_cids.remove(&id);
        self.bindings.insert(id, repr);
    }

    fn bind_func_entry_val(
        &mut self,
        fkey: PureFuncKey,
        scope: PrimeScope,
        k_local: LocalId,
        val_ident: String,
    ) {
        self.func_entry_vals
            .insert((fkey, scope, k_local), val_ident);
    }
}

#[derive(Clone, Copy)]
enum EvalMode {
    Pure {
        sv: &'static str,
        in_prime: &'static str,
    },
    Action {
        in_prime: bool,
    },
}

fn emit_thunk_unchanged_expr(expr: &HirExpr) -> Option<String> {
    match expr {
        HirExpr::StateVar { var, .. } => Some(format!("solver.unchanged_var(VarId({}))", var.0)),
        HirExpr::LocalVar { local, .. } => Some(format!(
            "captured.iter().rev().find_map(|(k, v)| if k.0 == {} {{ if let FastVal::Thunk {{ id, captured, in_prime: false, .. }} = v {{ self.fast_thunk_unchanged(solver, *id, captured, depth + 1) }} else {{ None }} }} else {{ None }})?",
            local.0
        )),
        HirExpr::Tuple(items, _) if !items.is_empty() => {
            let mut parts = Vec::with_capacity(items.len());
            for it in items {
                parts.push(emit_thunk_unchanged_expr(it)?);
            }
            Some(format!("({})", parts.join(" && ")))
        }
        _ => None,
    }
}

fn spec_has_op_var_alias(spec: &CompiledSpec) -> bool {
    spec.ops.iter().any(|d| {
        d.params.is_empty()
            && match &d.body {
                OpBody::Expr(HirExpr::StateVar { .. }) => true,
                OpBody::Expr(HirExpr::Prime(inner, _)) => match inner.as_ref() {
                    HirExpr::StateVar { .. } => true,
                    HirExpr::OpCall { args, .. } => args.is_empty(),
                    _ => false,
                },
                _ => false,
            }
    })
}

impl<'a> FastEmitter<'a> {
    fn new(spec: &'a CompiledSpec, struct_name: &'a str, analysis: &'a SpecAnalysis<'a>) -> Self {
        let op_side_effect_or_overridable = compute_side_effect_flags(spec, true);
        let op_static_side_effect = compute_side_effect_flags(spec, false);
        let (spec_has_observable_fx, op_observable_fx_or_overridable) =
            compute_observable_fx_flags(spec);
        let op_may_prime_param = compute_may_prime_param_flags(spec);
        let op_has_huge_set_ctor = compute_huge_set_ctor_flags(spec);
        let has_op_var_alias = spec_has_op_var_alias(spec);
        Self {
            spec,
            struct_name,
            analysis,
            out: String::with_capacity(64 * 1024),
            cgu_outs: std::array::from_fn(|_| String::with_capacity(8 * 1024)),
            let_helper_cgu: std::array::from_fn(|_| String::new()),
            tmp_seq: 0,
            lbl_seq: 0,
            let_helper_seq: 0,
            op_side_effect_or_overridable,
            op_static_side_effect,
            spec_has_observable_fx,
            op_observable_fx_or_overridable,
            op_may_prime_param,
            op_has_huge_set_ctor,
            has_op_var_alias,
            closures: Vec::new(),
            closure_by_ptr: HashMap::new(),
            used_closures: HashSet::new(),
            closure_queue: Vec::new(),
            used_lazy_fast_ops: HashSet::new(),
            lazy_op_queue: Vec::new(),
            collect_scope: Vec::new(),
            box_action_targets: Vec::new(),
            box_inv_targets: Vec::new(),
            masked_inv_targets: Vec::new(),
            in_enabled_act: false,
        }
    }

    const fn cgu_bucket(id: usize) -> usize {
        id & (NUM_CGU_MODS - 1)
    }

    fn with_cgu_bucket(&mut self, bucket: usize, f: impl FnOnce(&mut Self)) {
        let mut buf = std::mem::take(&mut self.cgu_outs[bucket % NUM_CGU_MODS]);
        std::mem::swap(&mut self.out, &mut buf);
        f(self);
        std::mem::swap(&mut self.out, &mut buf);
        self.cgu_outs[bucket % NUM_CGU_MODS] = buf;
    }

    fn flush_cgu_modules(&mut self) {
        for bucket in 0..NUM_CGU_MODS {
            let body = std::mem::take(&mut self.cgu_outs[bucket]);
            let lets = std::mem::take(&mut self.let_helper_cgu[bucket]);
            if body.is_empty() && lets.is_empty() {
                continue;
            }
            let _ = writeln!(self.out, "\nmod cgu_{bucket} {{");
            let _ = writeln!(
                self.out,
                "#[allow(unused_imports, clippy::wildcard_imports)]\nuse super::*;"
            );
            self.out.push_str(&body);
            self.out.push_str(&lets);
            let _ = writeln!(self.out, "}}");
        }
    }

    fn mark_closure_used(&mut self, cid: usize) {
        if self.used_closures.insert(cid) {
            self.closure_queue.push(cid);
        }
    }

    fn mark_lazy_fast_op_used(&mut self, op_id: OpId) {
        if self.used_lazy_fast_ops.insert(op_id) {
            self.lazy_op_queue.push(op_id);
        }
    }

    fn can_emit_lazy_fast_op(&self, op_id: OpId) -> bool {
        let def = self.spec.op(op_id);
        def.overridable
            && self.has_compiled_fast_op(def)
            && matches!(def.body, OpBody::Expr(_))
            && !def.params.is_empty()
            && def.params.iter().all(|p| p.arity == 0)
            && !self.op_may_prime_param[usize::from(op_id.0)]
    }

    fn fn_name_op_lazy(op: &OpDef) -> String {
        format!("fast_op_lazy_{}_{}", op.id.0, sanitize_fast_ident(&op.name))
    }

    fn fn_path_op_lazy(op: &OpDef) -> String {
        format!(
            "cgu_{}::{}",
            Self::cgu_bucket(usize::from(op.id.0)),
            Self::fn_name_op_lazy(op)
        )
    }

    fn extract_func_key(&self, expr: &HirExpr) -> Option<PureFuncKey> {
        extract_pure_func_key_with_spec(self.spec, &self.op_static_side_effect, expr)
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let n = self.tmp_seq;
        self.tmp_seq += 1;
        format!("{prefix}_{n}")
    }

    fn fresh_lbl(&mut self, prefix: &str) -> String {
        let n = self.lbl_seq;
        self.lbl_seq += 1;
        format!("'{prefix}_{n}")
    }

    fn fn_name_op(op: &OpDef) -> String {
        format!("fast_op_{}_{}", op.id.0, sanitize_fast_ident(&op.name))
    }

    fn fn_path_op(op: &OpDef) -> String {
        format!(
            "cgu_{}::{}",
            Self::cgu_bucket(usize::from(op.id.0)),
            Self::fn_name_op(op)
        )
    }

    fn fn_name_op_masked(op: &OpDef) -> String {
        format!(
            "fast_op_masked_{}_{}",
            op.id.0,
            sanitize_fast_ident(&op.name)
        )
    }

    fn fn_path_op_masked(op: &OpDef) -> String {
        format!(
            "cgu_{}::{}",
            Self::cgu_bucket(usize::from(op.id.0)),
            Self::fn_name_op_masked(op)
        )
    }

    fn fn_name_act(op: &OpDef) -> String {
        format!("fast_act_{}_{}", op.id.0, sanitize_fast_ident(&op.name))
    }

    fn fn_path_act(op: &OpDef) -> String {
        format!(
            "cgu_{}::{}",
            Self::cgu_bucket(usize::from(op.id.0)),
            Self::fn_name_act(op)
        )
    }

    fn has_compiled_fast_op(&self, op: &OpDef) -> bool {
        let idx = usize::from(op.id.0);
        op.level != OpLevel::Temporal
            && !self.analysis.op_has_cyclic_zero_ary_let[idx]
            && !(op.level == OpLevel::Action
                && self.analysis.can_bind_fast_act[idx]
                && !self.analysis.op_called_as_value[idx])
    }

    // -----------------------------------------------------------------------
    // Closure & Thunk Collection
    // -----------------------------------------------------------------------

    fn collect_closures(&mut self) {
        for op in &self.spec.ops {
            let saved = self.collect_scope.len();
            for p in &op.params {
                self.collect_scope.push(p.local);
            }
            if let OpBody::Expr(expr) = &op.body {
                self.collect_expr_closures(expr);
            }
            self.collect_scope.truncate(saved);
        }
        for a in &self.spec.assumes {
            self.collect_expr_closures(&a.expr);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn collect_expr_closures(&mut self, expr: &'a HirExpr) {
        match expr {
            HirExpr::Lambda { params, body, span } => {
                let ptr = std::ptr::from_ref::<HirExpr>(expr) as usize;
                let captured = unique_used_locals(&self.collect_scope, body, params, None);
                let saved = self.collect_scope.len();
                for &p in params {
                    self.collect_scope.push(p);
                }
                self.collect_expr_closures(body);
                self.collect_scope.truncate(saved);
                if !self.closure_by_ptr.contains_key(&ptr) {
                    let id = self.closures.len();
                    self.closure_by_ptr.insert(ptr, id);
                    self.closures.push(OwnedClosure {
                        params: params.clone(),
                        body,
                        captured,
                        self_local: None,
                        sibling_closures: Vec::new(),
                        span: *span,
                        is_thunk: false,
                    });
                }
            }
            HirExpr::Let { defs, body, .. } => {
                self.collect_let_closures(defs, body);
            }
            HirExpr::Forall { binders, body, .. }
            | HirExpr::Exists { binders, body, .. }
            | HirExpr::SetMap {
                binders,
                expr: body,
                ..
            }
            | HirExpr::FuncCtor { binders, body, .. } => {
                let saved = self.collect_scope.len();
                for b in binders {
                    self.collect_expr_closures(&b.set);
                    push_pattern_locals(&b.pattern, &mut self.collect_scope);
                }
                self.collect_expr_closures(body);
                self.collect_scope.truncate(saved);
            }
            HirExpr::Choose { binder, body, .. }
            | HirExpr::SetFilter {
                binder, pred: body, ..
            } => {
                let saved = self.collect_scope.len();
                self.collect_expr_closures(&binder.set);
                push_pattern_locals(&binder.pattern, &mut self.collect_scope);
                self.collect_expr_closures(body);
                self.collect_scope.truncate(saved);
            }
            HirExpr::Except { base, updates, .. } => {
                self.collect_expr_closures(base);
                for u in updates {
                    for step in &u.path {
                        if let ExceptStep::Index(es) = step {
                            for e in es {
                                self.collect_expr_closures(e);
                            }
                        }
                    }
                    let saved = self.collect_scope.len();
                    self.collect_scope.push(u.at_local);
                    self.collect_expr_closures(&u.value);
                    self.collect_scope.truncate(saved);
                }
            }
            HirExpr::OpCall { args, .. } | HirExpr::LocalCall { args, .. } => {
                for a in args {
                    self.collect_expr_closures(a);
                    if !matches!(
                        a,
                        HirExpr::Bool(_)
                            | HirExpr::Int(_)
                            | HirExpr::Str(_)
                            | HirExpr::BuiltinSet(_)
                            | HirExpr::OpRef { .. }
                            | HirExpr::Lambda { .. }
                            | HirExpr::LocalVar { .. }
                    ) {
                        let ptr = std::ptr::from_ref::<HirExpr>(a) as usize;
                        if !self.closure_by_ptr.contains_key(&ptr) {
                            let captured = unique_used_locals(&self.collect_scope, a, &[], None);
                            let id = self.closures.len();
                            self.closure_by_ptr.insert(ptr, id);
                            self.closures.push(OwnedClosure {
                                params: Vec::new(),
                                body: a,
                                captured,
                                self_local: None,
                                sibling_closures: Vec::new(),
                                span: a.span().unwrap_or_default(),
                                is_thunk: true,
                            });
                        }
                    }
                }
            }
            _ => visit_expr_children(expr, &mut |c| self.collect_expr_closures(c)),
        }
    }

    fn collect_single_let_def(&mut self, d: &'a LocalOpDef) {
        let ptr = std::ptr::from_ref::<LocalOpDef>(d) as usize;
        let param_ids: Vec<LocalId> = d.params.iter().map(|p| p.local).collect();
        let self_local = (!d.params.is_empty()).then_some(d.local);
        let captured = unique_used_locals(&self.collect_scope, &d.body, &param_ids, self_local);
        if !self.closure_by_ptr.contains_key(&ptr) {
            let id = self.closures.len();
            self.closure_by_ptr.insert(ptr, id);
            self.closures.push(OwnedClosure {
                params: param_ids,
                body: &d.body,
                captured,
                self_local,
                sibling_closures: Vec::new(),
                span: d.span,
                is_thunk: d.params.is_empty(),
            });
        }
        if d.params.is_empty() {
            self.collect_expr_closures(&d.body);
            self.collect_scope.push(d.local);
        } else {
            self.collect_scope.push(d.local);
            let inner_saved = self.collect_scope.len();
            for p in &d.params {
                self.collect_scope.push(p.local);
            }
            self.collect_expr_closures(&d.body);
            self.collect_scope.truncate(inner_saved);
        }
    }

    fn let_sibling_group_end(defs: &[LocalOpDef]) -> Option<usize> {
        if defs.first().is_none_or(|d| d.params.is_empty()) {
            return None;
        }
        let end = LocalOpDef::mutual_group_end(defs, 0);
        let slice = &defs[..end];
        if slice.iter().filter(|d| !d.params.is_empty()).count() < 2 {
            return None;
        }
        let valid = !slice.iter().any(|pd| {
            !pd.params.is_empty()
                && slice.iter().any(|zd| {
                    zd.params.is_empty()
                        && !pd.params.iter().any(|p| p.local == zd.local)
                        && crate::opt::expr_uses_local(&pd.body, zd.local)
                })
        });
        valid.then_some(end)
    }

    fn collect_let_closures(&mut self, defs: &'a [LocalOpDef], body: &'a HirExpr) {
        let saved = self.collect_scope.len();
        let mut i = 0usize;
        while i < defs.len() {
            if let Some(group_len) = Self::let_sibling_group_end(&defs[i..]) {
                let slice = &defs[i..i + group_len];
                let mut sib_pairs: Vec<(LocalId, usize)> = Vec::new();
                let mut sib_locals: Vec<LocalId> = Vec::new();
                for d in slice {
                    if !d.params.is_empty() {
                        let ptr = std::ptr::from_ref::<LocalOpDef>(d) as usize;
                        let cid = if let Some(&existing) = self.closure_by_ptr.get(&ptr) {
                            existing
                        } else {
                            let id = self.closures.len();
                            self.closure_by_ptr.insert(ptr, id);
                            let param_ids: Vec<LocalId> =
                                d.params.iter().map(|p| p.local).collect();
                            self.closures.push(OwnedClosure {
                                params: param_ids,
                                body: &d.body,
                                captured: Vec::new(),
                                self_local: Some(d.local),
                                sibling_closures: Vec::new(),
                                span: d.span,
                                is_thunk: false,
                            });
                            id
                        };
                        sib_pairs.push((d.local, cid));
                        sib_locals.push(d.local);
                    }
                }
                for d in slice {
                    if !d.params.is_empty() {
                        let ptr = std::ptr::from_ref::<LocalOpDef>(d) as usize;
                        let cid = self.closure_by_ptr[&ptr];
                        let mut excluded: Vec<LocalId> =
                            Vec::with_capacity(d.params.len() + sib_locals.len());
                        excluded.extend(d.params.iter().map(|p| p.local));
                        excluded.extend_from_slice(&sib_locals);
                        let captured =
                            unique_used_locals(&self.collect_scope, &d.body, &excluded, None);
                        self.closures[cid].captured = captured;
                        self.closures[cid].sibling_closures.clone_from(&sib_pairs);
                    }
                }
                for &sl in &sib_locals {
                    self.collect_scope.push(sl);
                }
                for d in slice {
                    if d.params.is_empty() {
                        self.collect_single_let_def(d);
                    } else {
                        let inner_saved = self.collect_scope.len();
                        for p in &d.params {
                            self.collect_scope.push(p.local);
                        }
                        self.collect_expr_closures(&d.body);
                        self.collect_scope.truncate(inner_saved);
                    }
                }
                i += group_len;
            } else {
                self.collect_single_let_def(&defs[i]);
                i += 1;
            }
        }
        self.collect_expr_closures(body);
        self.collect_scope.truncate(saved);
    }

    // -----------------------------------------------------------------------
    // Static Tables & Runtime Prelude
    // -----------------------------------------------------------------------

    fn emit_static_tables(&mut self) {
        let _ = writeln!(self.out, "\n// === Fast Arena-Backed Engine ===");
        let _ = writeln!(
            self.out,
            "const FAST_NUM_VARS: usize = {};",
            self.spec.vars.len()
        );
        let _ = writeln!(self.out, "static FAST_STATIC_SHAPES: &[&[StrId]] = &[");
        for shape in &self.analysis.static_shapes {
            let _ = write!(self.out, "    &[");
            for sid in shape {
                let _ = write!(self.out, "StrId({}), ", sid.0);
            }
            let _ = writeln!(self.out, "],");
        }
        let _ = writeln!(self.out, "];");
        for (slot_idx, dep) in self.analysis.memo0_slot_deps.iter().enumerate() {
            if let Memo0SlotDep::Expr { called_ops, .. } = dep
                && !called_ops.is_empty()
            {
                let _ = write!(
                    self.out,
                    "static FAST_MEMO0_CALLED_{slot_idx}: &[OpId] = &["
                );
                for op in called_ops {
                    let _ = write!(self.out, "OpId({}), ", op.0);
                }
                let _ = writeln!(self.out, "];");
            }
        }
        let _ = writeln!(
            self.out,
            "static FAST_MEMO0_SLOT_DEPS: &[eistla_runtime::Memo0Dep] = &["
        );
        for (slot_idx, dep) in self.analysis.memo0_slot_deps.iter().enumerate() {
            match dep {
                Memo0SlotDep::None => {
                    let _ = writeln!(self.out, "    eistla_runtime::Memo0Dep::None,");
                }
                Memo0SlotDep::Op(op) => {
                    let _ = writeln!(
                        self.out,
                        "    eistla_runtime::Memo0Dep::Op(OpId({})),",
                        op.0
                    );
                }
                Memo0SlotDep::Expr {
                    direct_vars,
                    called_ops,
                } => {
                    if called_ops.is_empty() {
                        let _ = writeln!(
                            self.out,
                            "    eistla_runtime::Memo0Dep::Expr {{ direct_vars: {direct_vars}u128, called_ops: &[] }},"
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "    eistla_runtime::Memo0Dep::Expr {{ direct_vars: {direct_vars}u128, called_ops: FAST_MEMO0_CALLED_{slot_idx} }},"
                        );
                    }
                }
            }
        }
        let _ = writeln!(self.out, "];");
    }

    #[allow(clippy::too_many_lines)]
    fn emit_prelude(&mut self) {
        let sname = self.struct_name;
        let use_stack_partial = self.spec.vars.len() <= 128;
        let n_vars = self.spec.vars.len();

        let _ = writeln!(
            self.out,
            r#"
#[cold]
#[inline(never)]
fn fast_unbound_var_err(spec: &CompiledSpec, idx: usize, span: Span) -> EvalError {{
    let var = spec
        .vars
        .get(idx)
        .map_or_else(|| format!("var#{{idx}}"), |v| v.name.clone());
    EvalError::new(EvalErrorKind::UnboundVar {{ var }}, span)
}}

#[cold]
#[inline(never)]
#[allow(dead_code)]
fn fast_frame_cold(err: EvalError, name: &'static str, span: Span) -> EvalError {{
    err.with_frame(name.to_owned(), span)
}}

#[inline(always)]
#[allow(dead_code)]
fn fast_frame<T>(res: EvalResult<T>, name: &'static str, span: Span) -> EvalResult<T> {{
    match res {{
        Ok(v) => Ok(v),
        Err(e) => Err(fast_frame_cold(e, name, span)),
    }}
}}

#[allow(dead_code, clippy::too_many_lines)]
fn fast_visit_hir_children<'a, F: FnMut(&'a HirExpr)>(expr: &'a HirExpr, f: &mut F) {{
    match expr {{
        HirExpr::Bool(_)
        | HirExpr::Int(_)
        | HirExpr::Str(_)
        | HirExpr::BuiltinSet(_)
        | HirExpr::StateVar {{ .. }}
        | HirExpr::LocalVar {{ .. }}
        | HirExpr::Const {{ .. }}
        | HirExpr::OpRef {{ .. }} => {{}}
        HirExpr::OpCall {{ args, .. }}
        | HirExpr::LocalCall {{ args, .. }}
        | HirExpr::Builtin {{ args, .. }}
        | HirExpr::And(args, _)
        | HirExpr::Or(args, _)
        | HirExpr::SetEnum(args, _)
        | HirExpr::Cross(args, _)
        | HirExpr::Tuple(args, _) => args.iter().for_each(f),
        HirExpr::Lambda {{ body, .. }}
        | HirExpr::UnaryOp {{ expr: body, .. }}
        | HirExpr::Not(body, _)
        | HirExpr::Subset(body, _)
        | HirExpr::BigUnion(body, _)
        | HirExpr::Domain(body, _)
        | HirExpr::FieldAccess {{ record: body, .. }}
        | HirExpr::Prime(body, _)
        | HirExpr::Unchanged(body, _)
        | HirExpr::Enabled(body, _)
        | HirExpr::Always(body, _)
        | HirExpr::Eventually(body, _) => f(body),
        HirExpr::Implies(a, b, _)
        | HirExpr::Iff(a, b, _)
        | HirExpr::BinOp {{ lhs: a, rhs: b, .. }}
        | HirExpr::FuncSet {{ domain: a, codomain: b, .. }}
        | HirExpr::LeadsTo(a, b, _)
        | HirExpr::BoxAction {{ action: a, vars: b, .. }}
        | HirExpr::WeakFairness {{ vars: a, action: b, .. }}
        | HirExpr::StrongFairness {{ vars: a, action: b, .. }} => {{
            f(a);
            f(b);
        }}
        HirExpr::If {{ cond, then_br, else_br, .. }} => {{
            f(cond);
            f(then_br);
            f(else_br);
        }}
        HirExpr::Case {{ arms, other, .. }} => {{
            for (c, b) in arms {{
                f(c);
                f(b);
            }}
            if let Some(o) = other {{
                f(o);
            }}
        }}
        HirExpr::Let {{ defs, body, .. }} => {{
            for d in defs {{
                f(&d.body);
            }}
            f(body);
        }}
        HirExpr::Forall {{ binders, body, .. }}
        | HirExpr::Exists {{ binders, body, .. }}
        | HirExpr::SetMap {{ binders, expr: body, .. }}
        | HirExpr::FuncCtor {{ binders, body, .. }} => {{
            for b in binders {{
                f(&b.set);
            }}
            f(body);
        }}
        HirExpr::Choose {{ binder, body, .. }}
        | HirExpr::SetFilter {{ binder, pred: body, .. }} => {{
            f(&binder.set);
            f(body);
        }}
        HirExpr::FuncApp {{ func, args, .. }} => {{
            f(func);
            args.iter().for_each(f);
        }}
        HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) => {{
            for (_, e) in fields {{
                f(e);
            }}
        }}
        HirExpr::Except {{ base, updates, .. }} => {{
            f(base);
            for u in updates {{
                f(&u.value);
                for step in &u.path {{
                    if let ExceptStep::Index(es) = step {{
                        es.iter().for_each(&mut *f);
                    }}
                }}
            }}
        }}
    }}
}}"#
        );

        if use_stack_partial {
            let _ = writeln!(
                self.out,
                r"
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct FastStateView<'s, 'a> {{
    cur: &'s [eistla_ir::AVal<'a>],
    next: Option<&'s [eistla_ir::AVal<'a>]>,
    cur_mask: u128,
    next_mask: u128,
    complete_cur: bool,
    complete_next: bool,
}}

impl<'s, 'a> FastStateView<'s, 'a> {{
    #[inline(always)]
    const fn complete(
        cur: &'s [eistla_ir::AVal<'a>],
        next: Option<&'s [eistla_ir::AVal<'a>]>,
    ) -> Self {{
        let next_mask = if next.is_some() {{ u128::MAX }} else {{ 0 }};
        Self {{
            cur,
            next,
            cur_mask: u128::MAX,
            next_mask,
            complete_cur: true,
            complete_next: next.is_some(),
        }}
    }}

    #[inline(always)]
    const fn partial_init(partial: &'s [eistla_ir::AVal<'a>], bound_mask: u128) -> Self {{
        Self {{
            cur: partial,
            next: None,
            cur_mask: bound_mask,
            next_mask: 0,
            complete_cur: false,
            complete_next: false,
        }}
    }}

    #[inline(always)]
    const fn partial_next(
        cur: &'s [eistla_ir::AVal<'a>],
        partial: &'s [eistla_ir::AVal<'a>],
        bound_mask: u128,
    ) -> Self {{
        Self {{
            cur,
            next: Some(partial),
            cur_mask: u128::MAX,
            next_mask: bound_mask,
            complete_cur: true,
            complete_next: false,
        }}
    }}

    #[inline(always)]
    const fn has_complete_cur(&self) -> bool {{
        self.complete_cur
    }}

    #[inline(always)]
    fn eq_vars_direct(&self, shapes: &eistla_ir::ShapeTable, vars: &[usize]) -> Option<bool> {{
        if !self.complete_cur || !self.complete_next {{
            return None;
        }}
        let next = self.next?;
        for &vi in vars {{
            let &vc = self.cur.get(vi)?;
            let &vn = next.get(vi)?;
            if !vc.eq_val(vn, shapes) {{
                return Some(false);
            }}
        }}
        Some(true)
    }}

    #[inline(always)]
    fn get_var_cur(
        &self,
        spec: &CompiledSpec,
        idx: usize,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        if idx < 128
            && ((self.cur_mask >> idx) & 1) != 0
            && let Some(&v) = self.cur.get(idx)
        {{
            Ok(v)
        }} else {{
            Err(fast_unbound_var_err(spec, idx, span))
        }}
    }}

    #[inline(always)]
    fn get_var_next(
        &self,
        spec: &CompiledSpec,
        idx: usize,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        if let Some(nxt) = self.next
            && idx < 128
            && ((self.next_mask >> idx) & 1) != 0
            && let Some(&v) = nxt.get(idx)
        {{
            Ok(v)
        }} else {{
            Err(fast_unbound_var_err(spec, idx, span))
        }}
    }}

    #[inline(always)]
    fn get_var(
        &self,
        spec: &CompiledSpec,
        var: VarId,
        in_prime: bool,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        let idx = usize::from(var.0);
        if in_prime {{
            self.get_var_next(spec, idx, span)
        }} else {{
            self.get_var_cur(spec, idx, span)
        }}
    }}

    #[inline]
    fn cur_slice_checked(
        &self,
        spec: &CompiledSpec,
        in_prime: bool,
        span: Span,
        out_buf: &mut Vec<eistla_ir::AVal<'a>>,
    ) -> EvalResult<()> {{
        out_buf.clear();
        for idx in 0..spec.vars.len() {{
            out_buf.push(self.get_var(
                spec,
                VarId(u16::try_from(idx).unwrap_or(0)),
                in_prime,
                span,
            )?);
        }}
        Ok(())
    }}
}}"
            );
        } else {
            let _ = writeln!(
                self.out,
                r"
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum FastStateView<'s, 'a> {{
    Complete {{
        cur: &'s [eistla_ir::AVal<'a>],
        next: Option<&'s [eistla_ir::AVal<'a>]>,
    }},
    PartialDynNext {{
        cur: &'s [eistla_ir::AVal<'a>],
        partial: &'s [Option<eistla_ir::AVal<'a>>],
    }},
    PartialDynInit {{
        partial: &'s [Option<eistla_ir::AVal<'a>>],
    }},
}}

impl<'s, 'a> FastStateView<'s, 'a> {{
    #[inline]
    const fn complete(
        cur: &'s [eistla_ir::AVal<'a>],
        next: Option<&'s [eistla_ir::AVal<'a>]>,
    ) -> Self {{
        Self::Complete {{ cur, next }}
    }}

    #[inline]
    const fn has_complete_cur(&self) -> bool {{
        matches!(self, Self::Complete {{ .. }} | Self::PartialDynNext {{ .. }})
    }}

    #[inline]
    fn eq_vars_direct(&self, shapes: &eistla_ir::ShapeTable, vars: &[usize]) -> Option<bool> {{
        let Self::Complete {{ cur, next: Some(next) }} = *self else {{
            return None;
        }};
        for &vi in vars {{
            let &vc = cur.get(vi)?;
            let &vn = next.get(vi)?;
            if !vc.eq_val(vn, shapes) {{
                return Some(false);
            }}
        }}
        Some(true)
    }}

    #[inline]
    fn get_var_cur(
        &self,
        spec: &CompiledSpec,
        idx: usize,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        self.get_var(spec, VarId(u16::try_from(idx).unwrap_or(0)), false, span)
    }}

    #[inline]
    fn get_var_next(
        &self,
        spec: &CompiledSpec,
        idx: usize,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        self.get_var(spec, VarId(u16::try_from(idx).unwrap_or(0)), true, span)
    }}

    #[inline]
    fn get_var(
        &self,
        spec: &CompiledSpec,
        var: VarId,
        in_prime: bool,
        span: Span,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        let idx = usize::from(var.0);
        match *self {{
            Self::Complete {{ cur, next }} => {{
                if in_prime {{
                    next.and_then(|n| n.get(idx)).copied()
                }} else {{
                    cur.get(idx).copied()
                }}
            }}
            Self::PartialDynNext {{ cur, partial }} => {{
                if in_prime {{
                    partial.get(idx).copied().flatten()
                }} else {{
                    cur.get(idx).copied()
                }}
            }}
            Self::PartialDynInit {{ partial }} => {{
                if in_prime {{
                    None
                }} else {{
                    partial.get(idx).copied().flatten()
                }}
            }}
        }}
        .ok_or_else(|| fast_unbound_var_err(spec, idx, span))
    }}

    #[inline]
    fn cur_slice_checked(
        &self,
        spec: &CompiledSpec,
        in_prime: bool,
        span: Span,
        out_buf: &mut Vec<eistla_ir::AVal<'a>>,
    ) -> EvalResult<()> {{
        out_buf.clear();
        for idx in 0..spec.vars.len() {{
            out_buf.push(self.get_var(
                spec,
                VarId(u16::try_from(idx).unwrap_or(0)),
                in_prime,
                span,
            )?);
        }}
        Ok(())
    }}
}}"
            );
        }

        let _ = write!(
            self.out,
            r#"

#[allow(dead_code)]
#[derive(Clone, Copy)]
enum FastCallable<'a> {{
    Op(OpId),
    Closure {{
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
    }},
}}

#[allow(dead_code)]
#[derive(Clone, Copy)]
enum FastVal<'a> {{
    Val(eistla_ir::AVal<'a>),
    Thunk {{
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
        memo: Option<&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>>,
        in_prime: bool,
    }},
    Callable(FastCallable<'a>),
}}

#[allow(dead_code)]
fn isolate_enabled_fast_caps<'a>(
    bump: &'a eistla_ir::Bump,
    captured: &'a [(LocalId, FastVal<'a>)],
) -> &'a [(LocalId, FastVal<'a>)] {{
    if captured.is_empty() {{
        return captured;
    }}
    let mut out = Vec::with_capacity(captured.len());
    for &(id, val) in captured {{
        out.push((id, isolate_enabled_fast_val(bump, val)));
    }}
    bump.alloc_slice_copy(&out)
}}

#[allow(dead_code)]
fn isolate_enabled_fast_val<'a>(bump: &'a eistla_ir::Bump, val: FastVal<'a>) -> FastVal<'a> {{
    match val {{
        FastVal::Val(v) => FastVal::Val(v),
        FastVal::Thunk {{ id, captured, .. }} => FastVal::Thunk {{
            id,
            captured: isolate_enabled_fast_caps(bump, captured),
            memo: None,
            in_prime: false,
        }},
        FastVal::Callable(FastCallable::Op(op)) => FastVal::Callable(FastCallable::Op(op)),
        FastVal::Callable(FastCallable::Closure {{ id, captured }}) => {{
            FastVal::Callable(FastCallable::Closure {{
                id,
                captured: isolate_enabled_fast_caps(bump, captured),
            }})
        }}
    }}
}}

#[allow(dead_code)]
#[inline]
fn fast_depth_err(span: Span) -> EvalError {{
    EvalError::new(
        EvalErrorKind::EvalFailure {{
            message: "Maximum operator recursion depth exceeded".to_owned(),
        }},
        span,
    )
}}

#[allow(dead_code)]
#[inline]
fn fast_overflow_err(span: Span, msg: &str) -> EvalError {{
    EvalError::new(
        EvalErrorKind::EvalFailure {{
            message: msg.to_owned(),
        }},
        span,
    )
}}

#[allow(dead_code)]
#[inline]
fn fast_type_err(span: Span, msg: &str) -> EvalError {{
    EvalError::new(
        EvalErrorKind::TypeError {{
            message: msg.to_owned(),
        }},
        span,
    )
}}

#[allow(dead_code)]
#[inline]
fn fast_pow(a: i64, b: i64, span: Span) -> EvalResult<i64> {{
    if b < 0 {{
        return Err(fast_type_err(
            span,
            "Exponentiation exponent must be a non-negative integer",
        ));
    }}
    let exp = u32::try_from(b)
        .map_err(|_| fast_overflow_err(span, "Integer overflow in exponentiation"))?;
    a.checked_pow(exp)
        .ok_or_else(|| fast_overflow_err(span, "Integer overflow in exponentiation"))
}}

#[allow(dead_code)]
#[inline]
fn fast_bind_pattern<'a>(
    pat: &BinderPattern,
    elem: eistla_ir::AVal<'a>,
    span: Span,
    out: &mut Vec<(LocalId, FastVal<'a>)>,
) -> EvalResult<()> {{
    match pat {{
        BinderPattern::Single(id) => {{
            out.push((*id, FastVal::Val(elem)));
            Ok(())
        }}
        BinderPattern::Tuple(ids) => {{
            let seq = elem.as_seq(span)?;
            if seq.len() != ids.len() {{
                return Err(fast_type_err(span, "Tuple pattern length mismatch"));
            }}
            for (&id, &v) in ids.iter().zip(seq.iter()) {{
                out.push((id, FastVal::Val(v)));
            }}
            Ok(())
        }}
    }}
}}
"#
        );

        if use_stack_partial {
            let _ = write!(
                self.out,
                r#"
struct FastActSolver<'r, 'c, 's, 'a> {{
    eval: &'r {sname},
    ctx: &'a eistla_runtime::FastEvalCtx<'c>,
    bump: &'a eistla_ir::Bump,
    cache: Option<&'r mut eistla_runtime::StateCache<'s, 'a>>,
    is_init: bool,
    unprimed: &'r [eistla_ir::AVal<'a>],
    partial: [eistla_ir::AVal<'a>; {n_vars}],
    bound_mask: u128,
    assigned_mask: u128,
    cur_action: Option<(&'static str, Span)>,
    depth: usize,
}}

impl<'r, 'c, 's, 'a> FastActSolver<'r, 'c, 's, 'a> {{
    fn new(
        eval: &'r {sname},
        ctx: &'a eistla_runtime::FastEvalCtx<'c>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&'r mut eistla_runtime::StateCache<'s, 'a>>,
        is_init: bool,
        unprimed: &'r [eistla_ir::AVal<'a>],
    ) -> Self {{
        Self {{
            eval,
            ctx,
            bump,
            cache,
            is_init,
            unprimed,
            partial: [eistla_ir::AVal::bool_val(false); {n_vars}],
            bound_mask: 0,
            assigned_mask: 0,
            cur_action: None,
            depth: 0,
        }}
    }}

    #[inline]
    fn sv(&self) -> FastStateView<'_, 'a> {{
        if self.is_init {{
            FastStateView::partial_init(&self.partial, self.bound_mask)
        }} else {{
            FastStateView::partial_next(self.unprimed, &self.partial, self.bound_mask)
        }}
    }}

    #[inline]
    #[allow(dead_code)]
    fn split_sv_cache(
        &mut self,
    ) -> (
        FastStateView<'_, 'a>,
        Option<&mut eistla_runtime::StateCache<'s, 'a>>,
    ) {{
        let sv = if self.is_init {{
            FastStateView::partial_init(&self.partial, self.bound_mask)
        }} else {{
            FastStateView::partial_next(self.unprimed, &self.partial, self.bound_mask)
        }};
        (sv, self.cache.as_deref_mut())
    }}

    #[inline]
    const fn mark(&self) -> (u128, u128) {{
        (self.bound_mask, self.assigned_mask)
    }}

    #[inline(always)]
    const fn rollback(&mut self, mark: (u128, u128)) {{
        self.bound_mask = mark.0;
        self.assigned_mask = mark.1;
    }}

    #[inline(always)]
    fn is_bound(&self, idx: usize) -> bool {{
        idx < 128 && ((self.bound_mask >> idx) & 1) != 0
    }}

    #[inline(always)]
    fn bind_var(&mut self, var: VarId, val: eistla_ir::AVal<'a>) {{
        let idx = usize::from(var.0);
        let bit = 1u128 << idx;
        self.partial[idx] = val;
        self.bound_mask |= bit;
        self.assigned_mask |= bit;
    }}

    #[inline(always)]
    fn unchanged_var(&mut self, var: VarId) -> bool {{
        let idx = usize::from(var.0);
        let bit = 1u128 << idx;
        let cur_val = self.unprimed[idx];
        if (self.bound_mask & bit) == 0 {{
            self.partial[idx] = cur_val;
            self.bound_mask |= bit;
            true
        }} else {{
            self.partial[idx].eq_val(cur_val, self.ctx.shapes())
        }}
    }}

    #[inline(always)]
    #[allow(dead_code)]
    fn unchanged_vars(&mut self, vars: &[VarId]) -> bool {{
        for &var in vars {{
            if !self.unchanged_var(var) {{
                return false;
            }}
        }}
        true
    }}

    #[inline]
    fn compute_changed_vars(&self) -> u128 {{
        let mut changed = 0u128;
        let mut m = self.assigned_mask;
        while m != 0 {{
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            if !self.unprimed[idx].bitwise_eq(self.partial[idx]) {{
                changed |= 1u128 << idx;
            }}
        }}
        changed
    }}

    fn all_bound(&self) -> bool {{
        let all_mask = if {n_vars} == 128 {{
            u128::MAX
        }} else {{
            (1u128 << {n_vars}) - 1
        }};
        (self.bound_mask & all_mask) == all_mask
    }}

    fn first_unbound_name(&self) -> &str {{
        for (idx, v) in self.eval.spec.vars.iter().enumerate() {{
            if !self.is_bound(idx) {{
                return &v.name;
            }}
        }}
        "<unknown>"
    }}
}}
"#
            );
        } else {
            let _ = write!(
                self.out,
                r#"
struct FastActSolver<'r, 'c, 's, 'a> {{
    eval: &'r {sname},
    ctx: &'a eistla_runtime::FastEvalCtx<'c>,
    bump: &'a eistla_ir::Bump,
    cache: Option<&'r mut eistla_runtime::StateCache<'s, 'a>>,
    is_init: bool,
    unprimed: &'r [eistla_ir::AVal<'a>],
    partial: Vec<Option<eistla_ir::AVal<'a>>>,
    trail: Vec<usize>,
    assigned: Vec<bool>,
    cur_action: Option<(&'static str, Span)>,
    depth: usize,
}}

impl<'r, 'c, 's, 'a> FastActSolver<'r, 'c, 's, 'a> {{
    fn new(
        eval: &'r {sname},
        ctx: &'a eistla_runtime::FastEvalCtx<'c>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&'r mut eistla_runtime::StateCache<'s, 'a>>,
        is_init: bool,
        unprimed: &'r [eistla_ir::AVal<'a>],
    ) -> Self {{
        Self {{
            eval,
            ctx,
            bump,
            cache,
            is_init,
            unprimed,
            partial: vec![None; {n_vars}],
            trail: Vec::new(),
            assigned: vec![false; {n_vars}],
            cur_action: None,
            depth: 0,
        }}
    }}

    #[inline]
    fn sv(&self) -> FastStateView<'_, 'a> {{
        if self.is_init {{
            FastStateView::PartialDynInit {{
                partial: &self.partial,
            }}
        }} else {{
            FastStateView::PartialDynNext {{
                cur: self.unprimed,
                partial: &self.partial,
            }}
        }}
    }}

    #[inline]
    #[allow(dead_code)]
    fn split_sv_cache(
        &mut self,
    ) -> (
        FastStateView<'_, 'a>,
        Option<&mut eistla_runtime::StateCache<'s, 'a>>,
    ) {{
        let sv = if self.is_init {{
            FastStateView::PartialDynInit {{
                partial: &self.partial,
            }}
        }} else {{
            FastStateView::PartialDynNext {{
                cur: self.unprimed,
                partial: &self.partial,
            }}
        }};
        (sv, self.cache.as_deref_mut())
    }}

    #[inline]
    fn mark(&self) -> usize {{
        self.trail.len()
    }}

    #[inline(always)]
    fn rollback(&mut self, mark: usize) {{
        while self.trail.len() > mark {{
            if let Some(idx) = self.trail.pop() {{
                self.partial[idx] = None;
                self.assigned[idx] = false;
            }}
        }}
    }}

    #[inline(always)]
    fn is_bound(&self, idx: usize) -> bool {{
        self.partial[idx].is_some()
    }}

    #[inline(always)]
    fn bind_var(&mut self, var: VarId, val: eistla_ir::AVal<'a>) {{
        let idx = usize::from(var.0);
        self.partial[idx] = Some(val);
        self.assigned[idx] = true;
        self.trail.push(idx);
    }}

    #[inline(always)]
    fn unchanged_var(&mut self, var: VarId) -> bool {{
        let idx = usize::from(var.0);
        let cur_val = self.unprimed[idx];
        match self.partial[idx] {{
            None => {{
                self.partial[idx] = Some(cur_val);
                self.assigned[idx] = false;
                self.trail.push(idx);
                true
            }}
            Some(existing) => existing.eq_val(cur_val, self.ctx.shapes()),
        }}
    }}

    #[inline(always)]
    #[allow(dead_code)]
    fn unchanged_vars(&mut self, vars: &[VarId]) -> bool {{
        self.trail.reserve(vars.len());
        for &var in vars {{
            if !self.unchanged_var(var) {{
                return false;
            }}
        }}
        true
    }}

    fn compute_changed_vars(&self) -> u128 {{
        let mut changed = 0u128;
        for (idx, (cur_v, next_opt)) in self.unprimed.iter().zip(self.partial.iter()).enumerate() {{
            if idx < 128
                && self.assigned[idx]
                && let Some(nv) = next_opt
                && !cur_v.bitwise_eq(*nv)
            {{
                changed |= 1u128 << idx;
            }}
        }}
        changed
    }}

    fn all_bound(&self) -> bool {{
        self.partial.iter().all(Option::is_some)
    }}

    fn first_unbound_name(&self) -> &str {{
        for (idx, v) in self.eval.spec.vars.iter().enumerate() {{
            if self.partial[idx].is_none() {{
                return &v.name;
            }}
        }}
        "<unknown>"
    }}
}}
"#
            );
        }

        self.emit_generic_hir_evaluators();
    }

    #[allow(clippy::too_many_lines)]
    fn emit_generic_hir_evaluators(&mut self) {
        let sname = self.struct_name;
        let _ = writeln!(
            self.out,
            r#"
#[allow(dead_code)]
type FastDynSharedMemos<'a> =
    std::rc::Rc<[std::rc::Rc<std::cell::Cell<Option<eistla_ir::AVal<'a>>>>]>;

#[allow(dead_code)]
type FastDynSharedActive = std::rc::Rc<[std::cell::Cell<bool>]>;

#[allow(dead_code)]
struct FastDynActiveGuard<'p>(&'p std::cell::Cell<bool>);

impl Drop for FastDynActiveGuard<'_> {{
    fn drop(&mut self) {{
        self.0.set(false);
    }}
}}

#[allow(dead_code)]
struct FastDynPauseActive<'p>(&'p std::cell::Cell<bool>);

impl Drop for FastDynPauseActive<'_> {{
    fn drop(&mut self) {{
        self.0.set(true);
    }}
}}

#[allow(dead_code)]
#[derive(Clone)]
enum FastDynLocal<'e, 'a> {{
    Val(eistla_ir::AVal<'a>),
    Thunk {{
        expr: &'e HirExpr,
        captured: std::rc::Rc<[(LocalId, FastDynLocal<'e, 'a>)]>,
        siblings: &'e [LocalOpDef],
        shared_memos: Option<FastDynSharedMemos<'a>>,
        active_slot: Option<(FastDynSharedActive, usize)>,
        in_prime: bool,
        memoize: bool,
        memo: std::rc::Rc<std::cell::Cell<Option<eistla_ir::AVal<'a>>>>,
    }},
    FastThunk {{
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
        memo: Option<&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>>,
        in_prime: bool,
    }},
    Call(FastDynCall<'e, 'a>),
}}

#[allow(dead_code)]
struct FastDynActState<'p, 'e, 'r, 'c, 's, 'a> {{
    solver: &'p mut FastActSolver<'r, 'c, 's, 'a>,
    locals: Vec<(LocalId, FastDynLocal<'e, 'a>)>,
}}

#[allow(dead_code)]
#[derive(Clone)]
enum FastDynCall<'e, 'a> {{
    Op(OpId),
    Lambda {{
        params: &'e [LocalId],
        body: &'e HirExpr,
        captured: Vec<(LocalId, FastDynLocal<'e, 'a>)>,
    }},
    LocalOp {{
        def: &'e LocalOpDef,
        captured: Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        siblings: &'e [LocalOpDef],
        shared_memos: Option<FastDynSharedMemos<'a>>,
        shared_active: Option<FastDynSharedActive>,
    }},
    FastClosure {{
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
    }},
}}

#[allow(dead_code)]
fn push_dyn_recursive_siblings<'e, 'a>(
    siblings: &'e [LocalOpDef],
    base_captured: &[(LocalId, FastDynLocal<'e, 'a>)],
    in_prime: bool,
    memoize: bool,
    existing_memos: Option<&FastDynSharedMemos<'a>>,
    existing_active: Option<&FastDynSharedActive>,
    out: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
) {{
    let memos: FastDynSharedMemos<'a> = if let Some(m) = existing_memos {{
        std::rc::Rc::clone(m)
    }} else {{
        (0..siblings.len())
            .map(|_| std::rc::Rc::new(std::cell::Cell::new(None)))
            .collect::<Vec<_>>()
            .into()
    }};
    let active: FastDynSharedActive = if let Some(a) = existing_active {{
        std::rc::Rc::clone(a)
    }} else {{
        (0..siblings.len())
            .map(|_| std::cell::Cell::new(false))
            .collect::<Vec<_>>()
            .into()
    }};
    for s in siblings {{
        if !s.params.is_empty() {{
            out.push((
                s.local,
                FastDynLocal::Call(FastDynCall::LocalOp {{
                    def: s,
                    captured: base_captured.to_vec(),
                    siblings,
                    shared_memos: Some(std::rc::Rc::clone(&memos)),
                    shared_active: Some(std::rc::Rc::clone(&active)),
                }}),
            ));
        }}
    }}
    let cap_rc: std::rc::Rc<[(LocalId, FastDynLocal<'e, 'a>)]> =
        std::rc::Rc::from(base_captured);
    for (idx, s) in siblings.iter().enumerate() {{
        if s.params.is_empty() {{
            out.push((
                s.local,
                FastDynLocal::Thunk {{
                    expr: &s.body,
                    captured: std::rc::Rc::clone(&cap_rc),
                    siblings,
                    shared_memos: Some(std::rc::Rc::clone(&memos)),
                    active_slot: Some((std::rc::Rc::clone(&active), idx)),
                    in_prime,
                    memoize,
                    memo: std::rc::Rc::clone(&memos[idx]),
                }},
            ));
        }}
    }}
}}

#[allow(dead_code)]
fn dyn_bind_pattern<'e, 'a>(
    pat: &BinderPattern,
    elem: eistla_ir::AVal<'a>,
    span: Span,
    out: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
) -> EvalResult<()> {{
    match pat {{
        BinderPattern::Single(id) => {{
            out.push((*id, FastDynLocal::Val(elem)));
            Ok(())
        }}
        BinderPattern::Tuple(ids) => {{
            let seq = elem.as_seq(span)?;
            if seq.len() != ids.len() {{
                return Err(fast_type_err(span, "Tuple pattern length mismatch"));
            }}
            for (&id, &v) in ids.iter().zip(seq.iter()) {{
                out.push((id, FastDynLocal::Val(v)));
            }}
            Ok(())
        }}
    }}
}}

impl {sname} {{
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn to_fast_val_dyn<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        item: &FastDynLocal<'e, 'a>,
        sv: &FastStateView<'_, 'a>,
        call_in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<FastVal<'a>> {{
        match item {{
            FastDynLocal::Val(v) => Ok(FastVal::Val(*v)),
            FastDynLocal::Thunk {{
                expr,
                captured,
                siblings,
                shared_memos,
                active_slot,
                in_prime,
                memoize,
                memo,
            }} => {{
                let eff_in_prime = call_in_prime || *in_prime;
                let can_memo = *memoize && !eff_in_prime;
                if can_memo
                    && let Some(cached) = memo.get()
                {{
                    return Ok(FastVal::Val(cached));
                }}
                let _active_guard = if let Some((act, idx)) = active_slot {{
                    if act[*idx].get() {{
                        return Err(fast_depth_err(span));
                    }}
                    act[*idx].set(true);
                    Some(FastDynActiveGuard(&act[*idx]))
                }} else {{
                    None
                }};
                let mut sub = captured.to_vec();
                if !siblings.is_empty() {{
                    let memo_arg = if can_memo {{
                        shared_memos.as_ref()
                    }} else {{
                        None
                    }};
                    push_dyn_recursive_siblings(
                        siblings,
                        captured,
                        eff_in_prime,
                        can_memo,
                        memo_arg,
                        active_slot.as_ref().map(|(a, _)| a),
                        &mut sub,
                    );
                }}
                let v = self.eval_hir_dyn(ctx, bump, cache, expr, sv, eff_in_prime, &mut sub, depth + 1)?;
                if can_memo {{
                    memo.set(Some(v));
                }}
                Ok(FastVal::Val(v))
            }}
            FastDynLocal::FastThunk {{
                id,
                captured,
                memo,
                in_prime: tip,
            }} => Ok(FastVal::Thunk {{
                id: *id,
                captured: *captured,
                memo: if call_in_prime {{ None }} else {{ *memo }},
                in_prime: call_in_prime || *tip,
            }}),
            FastDynLocal::Call(FastDynCall::Op(op)) => Ok(FastVal::Callable(FastCallable::Op(*op))),
            FastDynLocal::Call(FastDynCall::FastClosure {{ id, captured }}) => {{
                Ok(FastVal::Callable(FastCallable::Closure {{
                    id: *id,
                    captured: *captured,
                }}))
            }}
            FastDynLocal::Call(FastDynCall::Lambda {{ .. }})
            | FastDynLocal::Call(FastDynCall::LocalOp {{ .. }}) => Err(fast_type_err(
                span,
                "Dynamic LAMBDA/local operator cannot cross compiled op boundary",
            )),
        }}
    }}

    #[allow(dead_code, clippy::too_many_lines)]
    fn visit_hir_children_dyn<'e, F>(expr: &'e HirExpr, f: &mut F)
    where
        F: FnMut(&'e HirExpr),
    {{
        match expr {{
            HirExpr::Bool(_)
            | HirExpr::Int(_)
            | HirExpr::Str(_)
            | HirExpr::BuiltinSet(_)
            | HirExpr::StateVar {{ .. }}
            | HirExpr::LocalVar {{ .. }}
            | HirExpr::Const {{ .. }}
            | HirExpr::OpRef {{ .. }} => {{}}
            HirExpr::OpCall {{ args, .. }}
            | HirExpr::LocalCall {{ args, .. }}
            | HirExpr::Builtin {{ args, .. }}
            | HirExpr::And(args, _)
            | HirExpr::Or(args, _)
            | HirExpr::SetEnum(args, _)
            | HirExpr::Cross(args, _)
            | HirExpr::Tuple(args, _) => args.iter().for_each(f),
            HirExpr::Lambda {{ body, .. }}
            | HirExpr::UnaryOp {{ expr: body, .. }}
            | HirExpr::Not(body, _)
            | HirExpr::Subset(body, _)
            | HirExpr::BigUnion(body, _)
            | HirExpr::Domain(body, _)
            | HirExpr::FieldAccess {{ record: body, .. }}
            | HirExpr::Prime(body, _)
            | HirExpr::Unchanged(body, _)
            | HirExpr::Enabled(body, _)
            | HirExpr::Always(body, _)
            | HirExpr::Eventually(body, _) => f(body),
            HirExpr::Implies(a, b, _)
            | HirExpr::Iff(a, b, _)
            | HirExpr::BinOp {{ lhs: a, rhs: b, .. }}
            | HirExpr::FuncSet {{ domain: a, codomain: b, .. }}
            | HirExpr::LeadsTo(a, b, _)
            | HirExpr::BoxAction {{ action: a, vars: b, .. }}
            | HirExpr::WeakFairness {{ vars: a, action: b, .. }}
            | HirExpr::StrongFairness {{ vars: a, action: b, .. }} => {{
                f(a);
                f(b);
            }}
            HirExpr::If {{ cond, then_br, else_br, .. }} => {{
                f(cond);
                f(then_br);
                f(else_br);
            }}
            HirExpr::Case {{ arms, other, .. }} => {{
                for (c, b) in arms {{
                    f(c);
                    f(b);
                }}
                if let Some(o) = other {{
                    f(o);
                }}
            }}
            HirExpr::Let {{ defs, body, .. }} => {{
                for d in defs {{
                    f(&d.body);
                }}
                f(body);
            }}
            HirExpr::Forall {{ binders, body, .. }}
            | HirExpr::Exists {{ binders, body, .. }}
            | HirExpr::SetMap {{ binders, expr: body, .. }}
            | HirExpr::FuncCtor {{ binders, body, .. }} => {{
                for b in binders {{
                    f(&b.set);
                }}
                f(body);
            }}
            HirExpr::Choose {{ binder, body, .. }}
            | HirExpr::SetFilter {{ binder, pred: body, .. }} => {{
                f(&binder.set);
                f(body);
            }}
            HirExpr::FuncApp {{ func, args, .. }} => {{
                f(func);
                args.iter().for_each(f);
            }}
            HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) => {{
                for (_, e) in fields {{
                    f(e);
                }}
            }}
            HirExpr::Except {{ base, updates, .. }} => {{
                f(base);
                for u in updates {{
                    f(&u.value);
                    for step in &u.path {{
                        if let ExceptStep::Index(es) = step {{
                            es.iter().for_each(&mut *f);
                        }}
                    }}
                }}
            }}
        }}
    }}

    #[allow(dead_code)]
    fn expr_can_memo_dyn(ctx: &eistla_runtime::FastEvalCtx<'_>, expr: &HirExpr) -> bool {{
        match expr {{
            HirExpr::Prime(_, _)
            | HirExpr::Unchanged(_, _)
            | HirExpr::Enabled(_, _)
            | HirExpr::LocalCall {{ .. }} => false,
            HirExpr::Const {{ op, .. }} => {{
                ctx.resolve_op(*op) == *op || ctx.op_is_state_or_const(*op)
            }}
            HirExpr::OpCall {{ op, args, .. }} => {{
                ctx.op_is_state_or_const(*op)
                    && args.iter().all(|a| Self::expr_can_memo_dyn(ctx, a))
            }}
            _ => {{
                let mut ok = true;
                Self::visit_hir_children_dyn(expr, &mut |c| {{
                    if ok && !Self::expr_can_memo_dyn(ctx, c) {{
                        ok = false;
                    }}
                }});
                ok
            }}
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_arg_dyn<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        expr: &'e HirExpr,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        depth: usize,
    ) -> EvalResult<FastDynLocal<'e, 'a>> {{
        match expr {{
            HirExpr::OpRef {{ op, .. }} => Ok(FastDynLocal::Call(FastDynCall::Op(ctx.resolve_op(*op)))),
            HirExpr::Lambda {{ params, body, .. }} => Ok(FastDynLocal::Call(FastDynCall::Lambda {{
                params,
                body,
                captured: locals.clone(),
            }})),
            HirExpr::LocalVar {{ local, span }} => locals
                .iter()
                .rev()
                .find(|(id, _)| id == local)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| EvalError::new(EvalErrorKind::EvalFailure {{
                    message: format!("Unbound local variable {{local:?}}"),
                }}, *span)),
            HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) | HirExpr::BuiltinSet(_) => Ok(FastDynLocal::Val(
                self.eval_hir_dyn(ctx, bump, cache, expr, sv, in_prime, locals, depth)?,
            )),
            HirExpr::StateVar {{ .. }} => {{
                let memoize = !in_prime && sv.has_complete_cur();
                Ok(FastDynLocal::Thunk {{
                    expr,
                    captured: std::rc::Rc::from(locals.as_slice()),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    memo: std::rc::Rc::new(std::cell::Cell::new(None)),
                }})
            }}
            HirExpr::Const {{ cid, op, .. }} => {{
                if ctx.resolve_op(*op) == *op && let Some(v) = ctx.const_aval(*cid) {{
                    return Ok(FastDynLocal::Val(v));
                }}
                let memoize = !in_prime && sv.has_complete_cur() && Self::expr_can_memo_dyn(ctx, expr);
                Ok(FastDynLocal::Thunk {{
                    expr,
                    captured: std::rc::Rc::from(locals.as_slice()),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    memo: std::rc::Rc::new(std::cell::Cell::new(None)),
                }})
            }}
            _ => {{
                let memoize = !in_prime
                    && sv.has_complete_cur()
                    && !locals.iter().any(|(_, b)| matches!(
                        b,
                        FastDynLocal::Thunk {{ memoize: false, .. }} | FastDynLocal::FastThunk {{ memo: None, .. }}
                    ))
                    && Self::expr_can_memo_dyn(ctx, expr);
                Ok(FastDynLocal::Thunk {{
                    expr,
                    captured: std::rc::Rc::from(locals.as_slice()),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    memo: std::rc::Rc::new(std::cell::Cell::new(None)),
                }})
            }}
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn invoke_dyn_call<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        callable: FastDynCall<'e, 'a>,
        args: &[FastDynLocal<'e, 'a>],
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        if depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        match callable {{
            FastDynCall::Op(op) => {{
                if args.iter().any(|a| {{
                    matches!(
                        a,
                        FastDynLocal::Thunk {{ .. }}
                            | FastDynLocal::FastThunk {{ .. }}
                            | FastDynLocal::Call(
                                FastDynCall::Lambda {{ .. }} | FastDynCall::LocalOp {{ .. }}
                            )
                    )
                }}) {{
                    return self.eval_op_dyn_with_dargs(ctx, bump, cache, op, args, sv, in_prime, span, depth);
                }}
                let mut fargs = Vec::with_capacity(args.len());
                for a in args {{
                    fargs.push(self.to_fast_val_dyn(ctx, bump, cache.as_deref_mut(), a, sv, in_prime, span, depth)?);
                }}
                self.dispatch_op_fast(ctx, bump, cache, op, sv, in_prime, &fargs, span, depth)
            }}
            FastDynCall::Lambda {{
                params,
                body,
                captured,
            }} => {{
                if params.len() != args.len() {{
                    return Err(fast_type_err(span, "LAMBDA argument count mismatch"));
                }}
                let mut sub = captured;
                for (&p, a) in params.iter().zip(args.iter()) {{
                    sub.push((p, a.clone()));
                }}
                self.eval_hir_dyn(ctx, bump, cache, body, sv, in_prime, &mut sub, depth + 1)
            }}
            FastDynCall::LocalOp {{
                def,
                captured,
                siblings,
                shared_memos,
                shared_active,
            }} => {{
                if def.params.len() != args.len() {{
                    return Err(fast_type_err(span, "Local operator argument count mismatch"));
                }}
                let base_captured = captured;
                let mut sub = base_captured.clone();
                if siblings.is_empty() {{
                    sub.push((
                        def.local,
                        FastDynLocal::Call(FastDynCall::LocalOp {{
                            def,
                            captured: base_captured,
                            siblings: &[],
                            shared_memos: None,
                            shared_active: None,
                        }}),
                    ));
                }} else {{
                    let memo_arg = if in_prime {{
                        None
                    }} else {{
                        shared_memos.as_ref()
                    }};
                    push_dyn_recursive_siblings(
                        siblings,
                        &base_captured,
                        in_prime,
                        !in_prime,
                        memo_arg,
                        shared_active.as_ref(),
                        &mut sub,
                    );
                }}
                for (p, a) in def.params.iter().zip(args.iter()) {{
                    sub.push((p.local, a.clone()));
                }}
                self.eval_hir_dyn(ctx, bump, cache, &def.body, sv, in_prime, &mut sub, depth + 1)
                    .map_err(|err| err.with_frame(def.name.clone(), span))
            }}
            FastDynCall::FastClosure {{ id, captured }} => {{
                let mut fargs = Vec::with_capacity(args.len());
                for a in args {{
                    fargs.push(self.to_fast_val_dyn(ctx, bump, cache.as_deref_mut(), a, sv, in_prime, span, depth)?);
                }}
                self.invoke_callable_fast(
                    ctx,
                    bump,
                    cache,
                    FastCallable::Closure {{ id, captured }},
                    &fargs,
                    sv,
                    in_prime,
                    span,
                    depth,
                )
            }}
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_op_dyn_with_dargs<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        args: &[FastDynLocal<'e, 'a>],
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        if depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        let resolved = ctx.resolve_op(op);
        let r_idx = usize::from(resolved.0);
        if r_idx >= self.spec.ops.len() {{
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {{
                    message: format!("Unknown operator id {{}}", resolved.0),
                }},
                span,
            ));
        }}
        let def = self.spec.op(resolved);
        if args.len() != def.params.len() {{
            return Err(fast_type_err(span, "Operator arity mismatch").with_frame(def.name.clone(), span));
        }}
        match &def.body {{
            OpBody::Expr(expr) => {{
                let mut locals = Vec::with_capacity(def.params.len());
                for (p, a) in def.params.iter().zip(args.iter()) {{
                    let dl = if p.arity == 0 {{
                        match a {{
                            FastDynLocal::Val(v) => FastDynLocal::Val(*v),
                            FastDynLocal::Thunk {{ .. }} | FastDynLocal::FastThunk {{ .. }} => a.clone(),
                            FastDynLocal::Call(_) => {{
                                return Err(fast_type_err(span, "Operator passed where value expected"));
                            }}
                        }}
                    }} else if matches!(a, FastDynLocal::Call(_)) {{
                        a.clone()
                    }} else {{
                        return Err(fast_type_err(span, "Expected operator argument for higher-order parameter"));
                    }};
                    locals.push((p.local, dl));
                }}
                self.eval_hir_dyn(ctx, bump, cache, expr, sv, in_prime, &mut locals, depth + 1)
                    .map_err(|err| err.with_frame(def.name.clone(), span))
            }}
            OpBody::Constant(cid) => if !def.params.is_empty() {{
                Err(EvalError::new(
                    EvalErrorKind::ConfigError {{
                        message: format!("Higher-order constant `{{}}` must be overridden with `<-`", def.name),
                    }},
                    span,
                ))
            }} else {{
                ctx.const_aval(*cid).ok_or_else(|| EvalError::new(
                    EvalErrorKind::ConfigError {{
                        message: format!("Constant `{{}}` is not assigned a value", def.name),
                    }},
                    span,
                ))
            }},
            OpBody::Extern(eid) => ctx.extern_aval(*eid).ok_or_else(|| EvalError::new(
                EvalErrorKind::EvalFailure {{
                    message: format!("Extern symbol `{{}}` is not bound", def.name),
                }},
                span,
            )),
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_op_dyn_with_dargs<'e, 'r, 'c, 's, 'a>(
        &'e self,
        st: &mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>,
        op: OpId,
        args: &[FastDynLocal<'e, 'a>],
        span: Span,
        cont: &mut (dyn FnMut(&mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        if st.solver.depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
        let resolved = ctx.resolve_op(op);
        let r_idx = usize::from(resolved.0);
        if r_idx >= self.spec.ops.len() {{
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {{
                    message: format!("Unknown operator id {{}}", resolved.0),
                }},
                span,
            ));
        }}
        let def = self.spec.op(resolved);
        if args.len() != def.params.len() {{
            return Err(fast_type_err(span, "Operator arity mismatch").with_frame(def.name.clone(), span));
        }}
        match &def.body {{
            OpBody::Expr(expr) => {{
                let mut locals = Vec::with_capacity(def.params.len());
                for (p, a) in def.params.iter().zip(args.iter()) {{
                    let dl = if p.arity == 0 {{
                        match a {{
                            FastDynLocal::Val(v) => FastDynLocal::Val(*v),
                            FastDynLocal::Thunk {{ .. }} | FastDynLocal::FastThunk {{ .. }} => a.clone(),
                            FastDynLocal::Call(_) => {{
                                return Err(fast_type_err(span, "Operator passed where value expected"));
                            }}
                        }}
                    }} else if matches!(a, FastDynLocal::Call(_)) {{
                        a.clone()
                    }} else {{
                        return Err(fast_type_err(span, "Expected operator argument for higher-order parameter"));
                    }};
                    locals.push((p.local, dl));
                }}
                let _saved_action = st.solver.cur_action;
                if !st.solver.is_init
                    && st.solver.cur_action.is_none()
                    && def.level == OpLevel::Action
                    && !matches!(
                        expr,
                        HirExpr::Or(_, _) | HirExpr::And(_, _) | HirExpr::Exists {{ .. }}
                    )
                {{
                    st.solver.cur_action = fast_op_name_span(resolved);
                }}
                let saved_depth = st.solver.depth;
                st.solver.depth += 1;
                let mut outer = std::mem::replace(&mut st.locals, locals);
                let res = self.solve_hir_dyn(st, expr, &mut |st2| {{
                    std::mem::swap(&mut st2.locals, &mut outer);
                    let keep = cont(st2);
                    std::mem::swap(&mut st2.locals, &mut outer);
                    keep
                }});
                st.solver.depth = saved_depth;
                st.solver.cur_action = _saved_action;
                st.locals = outer;
                res.map_err(|err| err.with_frame(def.name.clone(), span))
            }}
            _ => {{
                let _ok = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_op_dyn_with_dargs(ctx, bump, cache, resolved, args, &sv, false, span, depth)?
                        .as_bool(span)?
                }};
                if _ok {{ cont(st) }} else {{ Ok(true) }}
            }}
        }}
    }}

    fn disable_dyn_thunk_memo_local<'e, 'a>(
        bump: &'a eistla_ir::Bump,
        item: &FastDynLocal<'e, 'a>,
    ) -> FastDynLocal<'e, 'a> {{
        match item {{
            FastDynLocal::Val(v) => FastDynLocal::Val(*v),
            FastDynLocal::Thunk {{
                expr,
                captured,
                siblings,
                active_slot,
                ..
            }} => FastDynLocal::Thunk {{
                expr,
                captured: std::rc::Rc::from(Self::disable_dyn_thunk_memo(bump, captured)),
                siblings,
                shared_memos: None,
                active_slot: active_slot.clone(),
                in_prime: false,
                memoize: false,
                memo: std::rc::Rc::new(std::cell::Cell::new(None)),
            }},
            FastDynLocal::FastThunk {{ id, captured, .. }} => FastDynLocal::FastThunk {{
                id: *id,
                captured: isolate_enabled_fast_caps(bump, *captured),
                memo: None,
                in_prime: false,
            }},
            FastDynLocal::Call(FastDynCall::Op(op)) => FastDynLocal::Call(FastDynCall::Op(*op)),
            FastDynLocal::Call(FastDynCall::FastClosure {{ id, captured }}) => {{
                FastDynLocal::Call(FastDynCall::FastClosure {{
                    id: *id,
                    captured: isolate_enabled_fast_caps(bump, *captured),
                }})
            }}
            FastDynLocal::Call(FastDynCall::Lambda {{
                params,
                body,
                captured,
            }}) => FastDynLocal::Call(FastDynCall::Lambda {{
                params,
                body,
                captured: Self::disable_dyn_thunk_memo(bump, captured),
            }}),
            FastDynLocal::Call(FastDynCall::LocalOp {{
                def,
                captured,
                siblings,
                shared_active,
                ..
            }}) => {{
                FastDynLocal::Call(FastDynCall::LocalOp {{
                    def,
                    captured: Self::disable_dyn_thunk_memo(bump, captured),
                    siblings,
                    shared_memos: None,
                    shared_active: shared_active.clone(),
                }})
            }}
        }}
    }}

    fn disable_dyn_thunk_memo<'e, 'a>(
        bump: &'a eistla_ir::Bump,
        locals: &[(LocalId, FastDynLocal<'e, 'a>)],
    ) -> Vec<(LocalId, FastDynLocal<'e, 'a>)> {{
        locals
            .iter()
            .map(|(id, v)| (*id, Self::disable_dyn_thunk_memo_local(bump, v)))
            .collect()
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_hir_dyn<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        expr: &'e HirExpr,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        match expr {{
            HirExpr::Bool(b) => Ok(eistla_ir::AVal::bool_val(*b)),
            HirExpr::Int(n) => Ok(eistla_ir::AVal::int(*n)),
            HirExpr::Str(s) => Ok(eistla_ir::AVal::str_id(*s)),
            HirExpr::BuiltinSet(bs) => Ok(eistla_ir::AVal::make_builtin_set(*bs, bump)),
            HirExpr::StateVar {{ var, span }} => sv.get_var(&self.spec, *var, in_prime, *span),
            HirExpr::LocalVar {{ local, span }} => {{
                let found = locals
                    .iter()
                    .rev()
                    .find(|(id, _)| id == local)
                    .map(|(_, v)| v.clone());
                match found {{
                    Some(FastDynLocal::Val(v)) => Ok(v),
                    Some(FastDynLocal::Thunk {{
                        expr: te,
                        captured,
                        siblings,
                        shared_memos,
                        active_slot,
                        in_prime: tip,
                        memoize,
                        memo,
                    }}) => {{
                        let eff_in_prime = in_prime || tip;
                        let can_memo = memoize && !eff_in_prime;
                        if can_memo
                            && let Some(cached) = memo.get()
                        {{
                            return Ok(cached);
                        }}
                        let _active_guard = if let Some((ref act, idx)) = active_slot {{
                            if act[idx].get() {{
                                return Err(fast_depth_err(*span));
                            }}
                            act[idx].set(true);
                            Some(FastDynActiveGuard(&act[idx]))
                        }} else {{
                            None
                        }};
                        if depth > MAX_RECURSION_DEPTH {{
                            return Err(fast_depth_err(*span));
                        }}
                        let mut sub = captured.to_vec();
                        if !siblings.is_empty() {{
                            let memo_arg = if can_memo {{
                                shared_memos.as_ref()
                            }} else {{
                                None
                            }};
                            push_dyn_recursive_siblings(
                                siblings,
                                &captured,
                                eff_in_prime,
                                can_memo,
                                memo_arg,
                                active_slot.as_ref().map(|(a, _)| a),
                                &mut sub,
                            );
                        }}
                        let val = self.eval_hir_dyn(ctx, bump, cache, te, sv, eff_in_prime, &mut sub, depth + 1)?;
                        if can_memo {{
                            memo.set(Some(val));
                        }}
                        Ok(val)
                    }}
                    Some(FastDynLocal::FastThunk {{
                        id,
                        captured,
                        memo,
                        in_prime: tip,
                    }}) => {{
                        if depth > MAX_RECURSION_DEPTH {{
                            return Err(fast_depth_err(*span));
                        }}
                        self.resolve_fast_val(
                            ctx,
                            bump,
                            cache,
                            FastVal::Thunk {{
                                id,
                                captured,
                                memo,
                                in_prime: tip,
                            }},
                            sv,
                            in_prime,
                            *span,
                            depth,
                        )
                    }}
                    Some(FastDynLocal::Call(_)) => Err(fast_type_err(
                        *span,
                        "Higher-order operator parameter used as a value",
                    )),
                    None => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {{
                            message: format!("Unbound local variable {{local:?}}"),
                        }},
                        *span,
                    )),
                }}
            }}
            HirExpr::Const {{ cid, op, span }} => {{
                let resolved = ctx.resolve_op(*op);
                if resolved != *op {{
                    return self.dispatch_op_fast(
                        ctx,
                        bump,
                        cache,
                        resolved,
                        sv,
                        in_prime,
                        &[],
                        *span,
                        depth + 1,
                    );
                }}
                ctx.const_aval(*cid)
                    .ok_or_else(|| EvalError::new(
                        EvalErrorKind::ConfigError {{
                            message: format!(
                                "Constant `{{}}` is not assigned a value",
                                self.spec.op(*op).name
                            ),
                        }},
                        *span,
                    ))
            }}
            HirExpr::OpCall {{ op, args, span }} => {{
                let mut dargs = Vec::with_capacity(args.len());
                for a in args {{
                    dargs.push(self.eval_arg_dyn(ctx, bump, cache.as_deref_mut(), a, sv, in_prime, locals, depth)?);
                }}
                if dargs.iter().any(|a| {{
                    matches!(
                        a,
                        FastDynLocal::Thunk {{ .. }}
                            | FastDynLocal::FastThunk {{ .. }}
                            | FastDynLocal::Call(
                                FastDynCall::Lambda {{ .. }} | FastDynCall::LocalOp {{ .. }}
                            )
                    )
                }}) {{
                    return self.eval_op_dyn_with_dargs(ctx, bump, cache, *op, &dargs, sv, in_prime, *span, depth);
                }}
                let mut fargs = Vec::with_capacity(dargs.len());
                for d in &dargs {{
                    fargs.push(self.to_fast_val_dyn(ctx, bump, cache.as_deref_mut(), d, sv, in_prime, *span, depth)?);
                }}
                self.dispatch_op_fast(ctx, bump, cache, *op, sv, in_prime, &fargs, *span, depth)
            }}
            HirExpr::LocalCall {{ local, args, span }} => {{
                if depth > MAX_RECURSION_DEPTH {{
                    return Err(fast_depth_err(*span));
                }}
                let mut dargs = Vec::with_capacity(args.len());
                for a in args {{
                    dargs.push(self.eval_arg_dyn(ctx, bump, cache.as_deref_mut(), a, sv, in_prime, locals, depth)?);
                }}
                let target = locals
                    .iter()
                    .rev()
                    .find(|(id, _)| id == local)
                    .map(|(_, v)| v.clone());
                let Some(FastDynLocal::Call(callable)) = target else {{
                    return Err(fast_type_err(*span, "Local call target is not an operator"));
                }};
                self.invoke_dyn_call(ctx, bump, cache, callable, &dargs, sv, in_prime, *span, depth + 1)
            }}
            HirExpr::OpRef {{ span, .. }} | HirExpr::Lambda {{ span, .. }} => Err(fast_type_err(
                *span,
                "Operator reference or LAMBDA cannot be evaluated as a plain value",
            )),
            HirExpr::Not(inner, span) => {{
                let b = self.eval_hir_dyn(ctx, bump, cache, inner, sv, in_prime, locals, depth)?.as_bool(*span)?;
                Ok(eistla_ir::AVal::bool_val(!b))
            }}
            HirExpr::And(items, span) => {{
                for it in items {{
                    let b = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), it, sv, in_prime, locals, depth)?.as_bool(*span)?;
                    if !b {{
                        return Ok(eistla_ir::AVal::bool_val(false));
                    }}
                }}
                Ok(eistla_ir::AVal::bool_val(true))
            }}
            HirExpr::Or(items, span) => {{
                for it in items {{
                    let b = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), it, sv, in_prime, locals, depth)?.as_bool(*span)?;
                    if b {{
                        return Ok(eistla_ir::AVal::bool_val(true));
                    }}
                }}
                Ok(eistla_ir::AVal::bool_val(false))
            }}
            HirExpr::Implies(lhs, rhs, span) => {{
                let l = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), lhs, sv, in_prime, locals, depth)?.as_bool(*span)?;
                if !l {{
                    return Ok(eistla_ir::AVal::bool_val(true));
                }}
                let r = self.eval_hir_dyn(ctx, bump, cache, rhs, sv, in_prime, locals, depth)?.as_bool(*span)?;
                Ok(eistla_ir::AVal::bool_val(r))
            }}
            HirExpr::Iff(lhs, rhs, span) => {{
                let l = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), lhs, sv, in_prime, locals, depth)?.as_bool(*span)?;
                let r = self.eval_hir_dyn(ctx, bump, cache, rhs, sv, in_prime, locals, depth)?.as_bool(*span)?;
                Ok(eistla_ir::AVal::bool_val(l == r))
            }}
            HirExpr::If {{ cond, then_br, else_br, span }} => {{
                let c = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), cond, sv, in_prime, locals, depth)?.as_bool(*span)?;
                if c {{
                    self.eval_hir_dyn(ctx, bump, cache, then_br, sv, in_prime, locals, depth)
                }} else {{
                    self.eval_hir_dyn(ctx, bump, cache, else_br, sv, in_prime, locals, depth)
                }}
            }}
            HirExpr::Case {{ arms, other, span }} => {{
                for (c, b) in arms {{
                    let flag = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), c, sv, in_prime, locals, depth)?.as_bool(*span)?;
                    if flag {{
                        return self.eval_hir_dyn(ctx, bump, cache, b, sv, in_prime, locals, depth);
                    }}
                }}
                if let Some(o) = other {{
                    self.eval_hir_dyn(ctx, bump, cache, o, sv, in_prime, locals, depth)
                }} else {{
                    Err(fast_overflow_err(*span, "CASE expression had no matching arm and no OTHER"))
                }}
            }}
            HirExpr::Let {{ defs, body, .. }} => {{
                let saved = locals.len();
                let mut i = 0usize;
                while i < defs.len() {{
                    let forward_ref = defs[i..]
                        .iter()
                        .any(|d| defs[i].body.uses_local(d.local));
                    if defs[i].params.is_empty() && !forward_ref {{
                        locals.push((
                            defs[i].local,
                            FastDynLocal::Thunk {{
                                expr: &defs[i].body,
                                captured: std::rc::Rc::from(locals.as_slice()),
                                siblings: &[],
                                shared_memos: None,
                                active_slot: None,
                                in_prime,
                                memoize: !in_prime,
                                memo: std::rc::Rc::new(std::cell::Cell::new(None)),
                            }},
                        ));
                        i += 1;
                    }} else {{
                        let end = LocalOpDef::mutual_group_end(defs, i);
                        if end - i >= 2 || (end - i == 1 && defs[i].params.is_empty()) {{
                            let base_captured = locals.clone();
                            let sibs = &defs[i..end];
                            push_dyn_recursive_siblings(sibs, &base_captured, in_prime, !in_prime, None, None, locals);
                        }} else {{
                            locals.push((
                                defs[i].local,
                                FastDynLocal::Call(FastDynCall::LocalOp {{
                                    def: &defs[i],
                                    captured: locals.clone(),
                                    siblings: &[],
                                    shared_memos: None,
                                    shared_active: None,
                                }}),
                            ));
                        }}
                        i = end;
                    }}
                }}
                let res = self.eval_hir_dyn(ctx, bump, cache, body, sv, in_prime, locals, depth);
                locals.truncate(saved);
                res
            }}
            HirExpr::Forall {{ binders, body, span }} => {{
                let ok = self.eval_dyn_quant(ctx, bump, cache, true, binders, 0, body, sv, in_prime, locals, *span, depth)?;
                Ok(eistla_ir::AVal::bool_val(ok))
            }}
            HirExpr::Exists {{ binders, body, span }} => {{
                let ok = self.eval_dyn_quant(ctx, bump, cache, false, binders, 0, body, sv, in_prime, locals, *span, depth)?;
                Ok(eistla_ir::AVal::bool_val(ok))
            }}
            HirExpr::Choose {{ binder, body, span }} => {{
                let set_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &binder.set, sv, in_prime, locals, depth)?;
                ctx.choose(set_v, bump, *span, |elem| {{
                    let saved = locals.len();
                    let r = (|| -> EvalResult<bool> {{
                        dyn_bind_pattern(&binder.pattern, elem, binder.span, locals)?;
                        self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), body, sv, in_prime, locals, depth)?.as_bool(*span)
                    }})();
                    locals.truncate(saved);
                    r
                }})
            }}
            HirExpr::SetFilter {{ binder, pred, span }} => {{
                let set_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &binder.set, sv, in_prime, locals, depth)?;
                let mut acc = eistla_ir::BumpVec::new(bump);
                set_v.for_each_elem(ctx.shapes(), bump, *span, |elem| {{
                    let saved = locals.len();
                    let r = (|| -> EvalResult<bool> {{
                        dyn_bind_pattern(&binder.pattern, elem, binder.span, locals)?;
                        self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), pred, sv, in_prime, locals, depth)?.as_bool(*span)
                    }})();
                    locals.truncate(saved);
                    if r? {{
                        acc.push(elem);
                    }}
                    Ok(true)
                }})?;
                eistla_ir::AVal::normalize_set_vec(acc, ctx.shapes(), *span)
            }}
            HirExpr::SetMap {{ expr: map_e, binders, span }} => {{
                let mut acc = eistla_ir::BumpVec::new(bump);
                self.eval_dyn_set_map(ctx, bump, cache, map_e, binders, 0, sv, in_prime, locals, depth, &mut acc)?;
                eistla_ir::AVal::normalize_set_vec(acc, ctx.shapes(), *span)
            }}
            HirExpr::FuncCtor {{ binders, body, span }} => {{
                let mut pairs = eistla_ir::BumpVec::new(bump);
                let mut keys = Vec::with_capacity(binders.len());
                self.eval_dyn_func_ctor(ctx, bump, cache, binders, 0, body, sv, in_prime, locals, depth, &mut keys, &mut pairs)?;
                eistla_ir::AVal::normalize_func_vec(pairs, ctx.shapes(), *span)
            }}
            HirExpr::Except {{ base, updates, .. }} => {{
                let mut cur = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), base, sv, in_prime, locals, depth)?;
                for upd in updates {{
                    let mut steps = Vec::with_capacity(upd.path.len());
                    for st in &upd.path {{
                        match st {{
                            ExceptStep::Field(fid) => steps.push(eistla_ir::aval::ExceptStepVal::Field(*fid)),
                            ExceptStep::Index(es) => {{
                                let k = if es.len() == 1 {{
                                    self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &es[0], sv, in_prime, locals, depth)?
                                }} else {{
                                    let mut kv = eistla_ir::BumpVec::with_capacity(bump, es.len());
                                    for e in es {{
                                        kv.push(self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), e, sv, in_prime, locals, depth)?);
                                    }}
                                    eistla_ir::AVal::from_seq_vec(kv)
                                }};
                                steps.push(eistla_ir::aval::ExceptStepVal::Key(k));
                            }}
                        }}
                    }}
                    cur = cur.except_path(
                        &steps,
                        |old| {{
                            let saved = locals.len();
                            locals.push((upd.at_local, FastDynLocal::Val(old)));
                            let r = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &upd.value, sv, in_prime, locals, depth);
                            locals.truncate(saved);
                            r
                        }},
                        ctx.shapes(),
                        bump,
                        upd.span,
                    )?;
                }}
                Ok(cur)
            }}
            HirExpr::UnaryOp {{ op: UnaryOp::Neg, expr: inner, span }} => {{
                let n = self.eval_hir_dyn(ctx, bump, cache, inner, sv, in_prime, locals, depth)?.as_int(*span)?;
                n.checked_neg()
                    .map(eistla_ir::AVal::int)
                    .ok_or_else(|| fast_overflow_err(*span, "Integer overflow in unary negation"))
            }}
            HirExpr::BinOp {{ op, lhs, rhs, span }} => {{
                let l = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), lhs, sv, in_prime, locals, depth)?;
                let r = self.eval_hir_dyn(ctx, bump, cache, rhs, sv, in_prime, locals, depth)?;
                eval_binop_aval(*op, l, r, ctx.shapes(), bump, *span)
            }}
            HirExpr::SetEnum(items, span) => {{
                let mut vals = eistla_ir::BumpVec::with_capacity(bump, items.len());
                for it in items {{
                    vals.push(self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), it, sv, in_prime, locals, depth)?);
                }}
                eistla_ir::AVal::normalize_set_vec(vals, ctx.shapes(), *span)
            }}
            HirExpr::Tuple(items, _) => {{
                if items.is_empty() {{
                    return Ok(eistla_ir::AVal::empty_seq());
                }}
                let mut vals = eistla_ir::BumpVec::with_capacity(bump, items.len());
                for it in items {{
                    vals.push(self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), it, sv, in_prime, locals, depth)?);
                }}
                Ok(eistla_ir::AVal::from_seq_vec(vals))
            }}
            HirExpr::FieldAccess {{ record, field, span }} => {{
                let rec = self.eval_hir_dyn(ctx, bump, cache, record, sv, in_prime, locals, depth)?;
                rec.field_fast(*field, ctx.shapes(), *span)
            }}
            HirExpr::FuncApp {{ func, args, span }} => {{
                let f = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), func, sv, in_prime, locals, depth)?;
                let key = if args.len() == 1 {{
                    self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?
                }} else {{
                    let mut ks = eistla_ir::BumpVec::with_capacity(bump, args.len());
                    for a in args {{
                        ks.push(self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), a, sv, in_prime, locals, depth)?);
                    }}
                    eistla_ir::AVal::from_seq_vec(ks)
                }};
                f.apply_fast(key, ctx.shapes(), *span)
            }}
            HirExpr::Domain(inner, span) => {{
                let f = self.eval_hir_dyn(ctx, bump, cache, inner, sv, in_prime, locals, depth)?;
                f.domain(ctx.shapes(), bump, *span)
            }}
            HirExpr::Subset(inner, span) => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, inner, sv, in_prime, locals, depth)?;
                s.ensure_is_set(*span)?;
                Ok(eistla_ir::AVal::make_subset(s, bump))
            }}
            HirExpr::BigUnion(inner, span) => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, inner, sv, in_prime, locals, depth)?;
                s.big_union(ctx.shapes(), bump, *span)
            }}
            HirExpr::Cross(sets, span) => {{
                let mut vs = eistla_ir::BumpVec::with_capacity(bump, sets.len());
                for s in sets {{
                    vs.push(self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), s, sv, in_prime, locals, depth)?);
                }}
                eistla_ir::AVal::make_cross(vs.into_slice(), bump, *span)
            }}
            HirExpr::RecordCtor(fields, _) => {{
                if fields.is_empty() {{
                    return Ok(eistla_ir::AVal::empty_seq());
                }}
                let mut pairs = Vec::with_capacity(fields.len());
                for (k, e) in fields {{
                    pairs.push((*k, self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), e, sv, in_prime, locals, depth)?));
                }}
                Ok(eistla_ir::AVal::make_record_dynamic(&pairs, ctx.shapes(), bump))
            }}
            HirExpr::RecordSet(fields, span) => {{
                let mut pairs = eistla_ir::BumpVec::with_capacity(bump, fields.len());
                for (k, e) in fields {{
                    let sv_item = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), e, sv, in_prime, locals, depth)?;
                    sv_item.ensure_is_set(*span)?;
                    pairs.push((*k, sv_item));
                }}
                Ok(eistla_ir::AVal::make_record_set(pairs.into_slice(), bump))
            }}
            HirExpr::FuncSet {{ domain, codomain, span }} => {{
                let dom = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), domain, sv, in_prime, locals, depth)?;
                let cod = self.eval_hir_dyn(ctx, bump, cache, codomain, sv, in_prime, locals, depth)?;
                dom.ensure_is_set(*span)?;
                cod.ensure_is_set(*span)?;
                Ok(eistla_ir::AVal::make_func_set(dom, cod, ctx.shapes(), bump))
            }}
            HirExpr::Builtin {{ op, args, span }} => {{
                self.eval_builtin_dyn(ctx, bump, cache, *op, args, sv, in_prime, locals, *span, depth)
            }}
            HirExpr::Prime(inner, span) => {{
                if in_prime {{
                    return Err(fast_overflow_err(*span, "Nested prime (`''`) is invalid"));
                }}
                self.eval_hir_dyn(ctx, bump, cache, inner, sv, true, locals, depth)
            }}
            HirExpr::Unchanged(inner, span) => {{
                if in_prime {{
                    return Err(fast_overflow_err(*span, "Nested prime (`''`) is invalid"));
                }}
                self.check_unchanged_no_prime_dyn(ctx, inner, *span, depth, &mut Vec::new())?;
                let l = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), inner, sv, false, locals, depth)?;
                let r = self.eval_hir_dyn(ctx, bump, cache, inner, sv, true, locals, depth)?;
                l.tla_eq(r, ctx.shapes(), *span).map(eistla_ir::AVal::bool_val)
            }}
            HirExpr::Enabled(inner, span) => {{
                let mut cur_buf = Vec::with_capacity(self.spec.vars.len());
                sv.cur_slice_checked(&self.spec, in_prime, *span, &mut cur_buf)?;
                let sub_cache = if in_prime {{ None }} else {{ cache }};
                let mut sub = FastActSolver::new(self, ctx, bump, sub_cache, false, &cur_buf);
                sub.depth = depth;
                let mut found = false;
                let mut st = FastDynActState {{
                    solver: &mut sub,
                    locals: Self::disable_dyn_thunk_memo(bump, locals),
                }};
                let _ = self.solve_hir_dyn(&mut st, inner, &mut |_| {{
                    found = true;
                    Ok(false)
                }})?;
                Ok(eistla_ir::AVal::bool_val(found))
            }}
            HirExpr::Always(_, span)
            | HirExpr::Eventually(_, span)
            | HirExpr::LeadsTo(_, _, span)
            | HirExpr::BoxAction {{ span, .. }}
            | HirExpr::WeakFairness {{ span, .. }}
            | HirExpr::StrongFairness {{ span, .. }} => Err(fast_overflow_err(
                *span,
                "Temporal operator cannot be evaluated at state level",
            )),
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_dyn_quant<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        is_forall: bool,
        binders: &'e [Binder],
        idx: usize,
        body: &'e HirExpr,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<bool> {{
        if idx == binders.len() {{
            return self.eval_hir_dyn(ctx, bump, cache, body, sv, in_prime, locals, depth)?.as_bool(span);
        }}
        let b = &binders[idx];
        let set_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &b.set, sv, in_prime, locals, depth)?;
        let mut res = is_forall;
        set_v.for_each_elem(ctx.shapes(), bump, b.span, |elem| {{
            let saved = locals.len();
            let r = (|| -> EvalResult<bool> {{
                dyn_bind_pattern(&b.pattern, elem, b.span, locals)?;
                self.eval_dyn_quant(ctx, bump, cache.as_deref_mut(), is_forall, binders, idx + 1, body, sv, in_prime, locals, span, depth)
            }})();
            locals.truncate(saved);
            if r? == !is_forall {{
                res = !is_forall;
                return Ok(false);
            }}
            Ok(true)
        }})?;
        Ok(res)
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_dyn_set_map<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        map_e: &'e HirExpr,
        binders: &'e [Binder],
        idx: usize,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        depth: usize,
        acc: &mut eistla_ir::BumpVec<'a, eistla_ir::AVal<'a>>,
    ) -> EvalResult<()> {{
        if idx == binders.len() {{
            acc.push(self.eval_hir_dyn(ctx, bump, cache, map_e, sv, in_prime, locals, depth)?);
            return Ok(());
        }}
        let b = &binders[idx];
        let set_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &b.set, sv, in_prime, locals, depth)?;
        set_v.for_each_elem(ctx.shapes(), bump, b.span, |elem| {{
            let saved = locals.len();
            let r = (|| -> EvalResult<()> {{
                dyn_bind_pattern(&b.pattern, elem, b.span, locals)?;
                self.eval_dyn_set_map(ctx, bump, cache.as_deref_mut(), map_e, binders, idx + 1, sv, in_prime, locals, depth, acc)
            }})();
            locals.truncate(saved);
            r?;
            Ok(true)
        }})?;
        Ok(())
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_dyn_func_ctor<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        binders: &'e [Binder],
        idx: usize,
        body: &'e HirExpr,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        depth: usize,
        keys: &mut Vec<eistla_ir::AVal<'a>>,
        pairs: &mut eistla_ir::BumpVec<'a, (eistla_ir::AVal<'a>, eistla_ir::AVal<'a>)>,
    ) -> EvalResult<()> {{
        if idx == binders.len() {{
            let k = if keys.len() == 1 {{
                keys[0]
            }} else {{
                eistla_ir::AVal::make_seq(keys, bump)
            }};
            let v = self.eval_hir_dyn(ctx, bump, cache, body, sv, in_prime, locals, depth)?;
            pairs.push((k, v));
            return Ok(());
        }}
        let b = &binders[idx];
        let set_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &b.set, sv, in_prime, locals, depth)?;
        set_v.for_each_elem(ctx.shapes(), bump, b.span, |elem| {{
            let saved = locals.len();
            keys.push(elem);
            let r = (|| -> EvalResult<()> {{
                dyn_bind_pattern(&b.pattern, elem, b.span, locals)?;
                self.eval_dyn_func_ctor(ctx, bump, cache.as_deref_mut(), binders, idx + 1, body, sv, in_prime, locals, depth, keys, pairs)
            }})();
            keys.pop();
            locals.truncate(saved);
            r?;
            Ok(true)
        }})?;
        Ok(())
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_builtin_dyn<'e, 'a>(
        &'e self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: BuiltinOp,
        args: &'e [HirExpr],
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        match op {{
            BuiltinOp::Cardinality if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                Ok(eistla_ir::AVal::int(s.cardinality(ctx.shapes(), bump, span)?))
            }}
            BuiltinOp::IsFiniteSet if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                Ok(eistla_ir::AVal::bool_val(s.is_finite_set(ctx.shapes(), span)?))
            }}
            BuiltinOp::Len if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                let len = i64::try_from(s.as_seq(span)?.len()).map_err(|_| fast_overflow_err(span, "Sequence length exceeds i64"))?;
                Ok(eistla_ir::AVal::int(len))
            }}
            BuiltinOp::Head if args.len() == 1 => {{
                self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?.seq_head(span)
            }}
            BuiltinOp::Tail if args.len() == 1 => {{
                self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?.seq_tail(span)
            }}
            BuiltinOp::SubSeq if args.len() == 3 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let m = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[1], sv, in_prime, locals, depth)?.as_int(span)?;
                let n = self.eval_hir_dyn(ctx, bump, cache, &args[2], sv, in_prime, locals, depth)?.as_int(span)?;
                s.subseq(m, n, span)
            }}
            BuiltinOp::Append if args.len() == 2 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let e = self.eval_hir_dyn(ctx, bump, cache, &args[1], sv, in_prime, locals, depth)?;
                s.append(e, bump, span)
            }}
            BuiltinOp::SelectSeq if args.len() == 2 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let items = s.as_seq(span)?;
                let pred = match self.eval_arg_dyn(ctx, bump, cache.as_deref_mut(), &args[1], sv, in_prime, locals, depth)? {{
                    FastDynLocal::Call(c) => c,
                    _ => return Err(fast_type_err(span, "SelectSeq second argument must be an operator or LAMBDA")),
                }};
                if self.dyn_callable_arity(ctx, &pred) != Some(1) {{
                    return Err(fast_type_err(span, "SelectSeq predicate must take 1 argument"));
                }}
                let mut acc = eistla_ir::BumpVec::with_capacity(bump, items.len());
                for &el in items {{
                    let ok = self.invoke_dyn_call(ctx, bump, cache.as_deref_mut(), pred.clone(), &[FastDynLocal::Val(el)], sv, in_prime, span, depth)?.as_bool(span)?;
                    if ok {{
                        acc.push(el);
                    }}
                }}
                Ok(if acc.is_empty() {{ eistla_ir::AVal::empty_seq() }} else {{ eistla_ir::AVal::from_seq_vec(acc) }})
            }}
            BuiltinOp::Seq if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                s.ensure_is_set(span)?;
                Ok(eistla_ir::AVal::make_seq_set(s, bump))
            }}
            BuiltinOp::Print if args.len() == 2 => {{
                let out_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let ret_v = self.eval_hir_dyn(ctx, bump, cache, &args[1], sv, in_prime, locals, depth)?;
                Ok(ctx.eval_print(out_v, ret_v))
            }}
            BuiltinOp::PrintT if args.len() == 1 => {{
                let out_v = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                Ok(ctx.eval_print_t(out_v))
            }}
            BuiltinOp::Assert if args.len() == 2 => {{
                let cond_v = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let msg = self.eval_hir_dyn(ctx, bump, cache, &args[1], sv, in_prime, locals, depth)?;
                let cond = cond_v.as_bool(span)?;
                ctx.eval_assert(cond, msg, span)
            }}
            BuiltinOp::Permutations if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                ctx.eval_permutations(s, bump, span)
            }}
            BuiltinOp::RandomElement if args.len() == 1 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                ctx.eval_random_element(s, bump, span)
            }}
            BuiltinOp::SortSeq if args.len() == 2 => {{
                let s = self.eval_hir_dyn(ctx, bump, cache.as_deref_mut(), &args[0], sv, in_prime, locals, depth)?;
                let _ = s.as_seq(span)?;
                let cmp = match self.eval_arg_dyn(ctx, bump, cache.as_deref_mut(), &args[1], sv, in_prime, locals, depth)? {{
                    FastDynLocal::Call(c) => c,
                    _ => return Err(fast_type_err(span, "SortSeq second argument must be an operator or LAMBDA")),
                }};
                if self.dyn_callable_arity(ctx, &cmp) != Some(2) {{
                    return Err(fast_type_err(span, "SortSeq comparator must take 2 arguments"));
                }}
                ctx.sort_seq(s, bump, span, &mut |a, b| {{
                    self.invoke_dyn_call(ctx, bump, cache.as_deref_mut(), cmp.clone(), &[FastDynLocal::Val(a), FastDynLocal::Val(b)], sv, in_prime, span, depth)?.as_bool(span)
                }})
            }}
            BuiltinOp::ToString if args.len() == 1 => {{
                let v = self.eval_hir_dyn(ctx, bump, cache, &args[0], sv, in_prime, locals, depth)?;
                Ok(ctx.eval_to_string(v))
            }}
            BuiltinOp::Any => Err(EvalError::new(
                EvalErrorKind::InfiniteSet {{
                    message: "TLC!Any cannot be evaluated directly".to_owned(),
                }},
                span,
            )),
            _ => Err(fast_type_err(span, "Invalid built-in arity")),
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_hir_dyn<'e, 'r, 'c, 's, 'a>(
        &'e self,
        st: &mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>,
        expr: &'e HirExpr,
        cont: &mut (dyn FnMut(&mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        match expr {{
            HirExpr::Bool(true) => cont(st),
            HirExpr::Bool(false) => Ok(true),
            HirExpr::And(items, _) => self.solve_conj_dyn(st, items, 0, cont),
            HirExpr::Or(items, _) => {{
                for it in items {{
                    let mark = st.solver.mark();
                    let saved_action = st.solver.cur_action;
                    if !st.solver.is_init && st.solver.cur_action.is_none() {{
                        st.solver.cur_action = infer_fast_action_label(&self.spec, st.solver.ctx, it);
                    }}
                    let res = self.solve_hir_dyn(st, it, cont);
                    st.solver.cur_action = saved_action;
                    st.solver.rollback(mark);
                    if !res? {{
                        return Ok(false);
                    }}
                }}
                Ok(true)
            }}
            HirExpr::Exists {{ binders, body, .. }} => {{
                self.solve_exists_dyn(st, binders, 0, body, cont)
            }}
            HirExpr::If {{ cond, then_br, else_br, span }} => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                let flag = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, cond, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                }};
                if flag {{
                    self.solve_hir_dyn(st, then_br, cont)
                }} else {{
                    self.solve_hir_dyn(st, else_br, cont)
                }}
            }}
            HirExpr::Implies(lhs, rhs, span) => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                let flag = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, lhs, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                }};
                if flag {{
                    self.solve_hir_dyn(st, rhs, cont)
                }} else {{
                    cont(st)
                }}
            }}
            HirExpr::Case {{ arms, other, span }} => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                for (c, b) in arms {{
                    let flag = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_hir_dyn(ctx, bump, cache, c, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                    }};
                    if flag {{
                        return self.solve_hir_dyn(st, b, cont);
                    }}
                }}
                if let Some(o) = other {{
                    self.solve_hir_dyn(st, o, cont)
                }} else {{
                    Err(fast_overflow_err(*span, "CASE expression had no matching arm and no OTHER"))
                }}
            }}
            HirExpr::Let {{ defs, body, .. }} => {{
                let saved = st.locals.len();
                let mut i = 0usize;
                while i < defs.len() {{
                    let forward_ref = defs[i..]
                        .iter()
                        .any(|d| defs[i].body.uses_local(d.local));
                    if defs[i].params.is_empty() && !forward_ref {{
                        let captured = std::rc::Rc::from(st.locals.as_slice());
                        st.locals.push((
                            defs[i].local,
                            FastDynLocal::Thunk {{
                                expr: &defs[i].body,
                                captured,
                                siblings: &[],
                                shared_memos: None,
                                active_slot: None,
                                in_prime: false,
                                memoize: false,
                                memo: std::rc::Rc::new(std::cell::Cell::new(None)),
                            }},
                        ));
                        i += 1;
                    }} else {{
                        let end = LocalOpDef::mutual_group_end(defs, i);
                        if end - i >= 2 || (end - i == 1 && defs[i].params.is_empty()) {{
                            let base_captured = st.locals.clone();
                            let sibs = &defs[i..end];
                            push_dyn_recursive_siblings(sibs, &base_captured, false, false, None, None, &mut st.locals);
                        }} else {{
                            let captured = st.locals.clone();
                            st.locals.push((
                                defs[i].local,
                                FastDynLocal::Call(FastDynCall::LocalOp {{
                                    def: &defs[i],
                                    captured,
                                    siblings: &[],
                                    shared_memos: None,
                                    shared_active: None,
                                }}),
                            ));
                        }}
                        i = end;
                    }}
                }}
                let res = self.solve_hir_dyn(st, body, cont);
                st.locals.truncate(saved);
                res
            }}
            HirExpr::OpCall {{ op, args, span }} => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                if st.solver.is_init {{
                    if depth > MAX_RECURSION_DEPTH {{
                        return Err(fast_depth_err(*span));
                    }}
                    let resolved = ctx.resolve_op(*op);
                    let def = self.spec.op(resolved);
                    if let OpBody::Expr(op_expr) = &def.body {{
                        let mut dargs = Vec::with_capacity(args.len());
                        for a in args {{
                            let d = {{
                                let (sv, cache) = st.solver.split_sv_cache();
                                self.eval_arg_dyn(ctx, bump, cache, a, &sv, false, &mut st.locals, depth)?
                            }};
                            dargs.push(d);
                        }}
                        if dargs.len() != def.params.len() {{
                            return Err(fast_type_err(*span, "Operator arity mismatch"));
                        }}
                        let mut sub = Vec::with_capacity(dargs.len());
                        for (p, a) in def.params.iter().zip(dargs) {{
                            sub.push((p.local, a));
                        }}
                        let mut outer = std::mem::replace(&mut st.locals, sub);
                        st.solver.depth += 1;
                        let r = self.solve_hir_dyn(st, op_expr, &mut |st2| {{
                            std::mem::swap(&mut st2.locals, &mut outer);
                            let keep = cont(st2);
                            std::mem::swap(&mut st2.locals, &mut outer);
                            keep
                        }});
                        st.solver.depth -= 1;
                        st.locals = outer;
                        return r.map_err(|err| err.with_frame(def.name.clone(), *span));
                    }}
                }}
                let mut dargs = Vec::with_capacity(args.len());
                for a in args {{
                    let d = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_arg_dyn(ctx, bump, cache, a, &sv, false, &mut st.locals, depth)?
                    }};
                    dargs.push(d);
                }}
                if dargs.iter().any(|a| {{
                    matches!(
                        a,
                        FastDynLocal::Thunk {{ .. }}
                            | FastDynLocal::FastThunk {{ .. }}
                            | FastDynLocal::Call(
                                FastDynCall::Lambda {{ .. }} | FastDynCall::LocalOp {{ .. }}
                            )
                    )
                }}) {{
                    return self.solve_op_dyn_with_dargs(st, *op, &dargs, *span, cont);
                }}
                let mut fargs = Vec::with_capacity(dargs.len());
                for d in &dargs {{
                    let fv = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.to_fast_val_dyn(ctx, bump, cache, d, &sv, false, *span, depth)?
                    }};
                    fargs.push(fv);
                }}
                let mut locals_slot = std::mem::take(&mut st.locals);
                let r = self.dispatch_act_fast(st.solver, *op, &fargs, *span, &mut |s| {{
                    let mut sub_st = FastDynActState {{
                        solver: s,
                        locals: std::mem::take(&mut locals_slot),
                    }};
                    let keep = cont(&mut sub_st);
                    locals_slot = sub_st.locals;
                    keep
                }});
                st.locals = locals_slot;
                r
            }}
            HirExpr::LocalCall {{ local, args, span }} => {{
                if st.solver.depth > MAX_RECURSION_DEPTH {{
                    return Err(fast_depth_err(*span));
                }}
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                let mut dargs = Vec::with_capacity(args.len());
                for a in args {{
                    let d = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_arg_dyn(ctx, bump, cache, a, &sv, false, &mut st.locals, depth)?
                    }};
                    dargs.push(d);
                }}
                let target = st.locals.iter().rev().find(|(id, _)| id == local).map(|(_, v)| v.clone());
                let Some(FastDynLocal::Call(callable)) = target else {{
                    return Err(fast_type_err(*span, "Local call target is not an operator"));
                }};
                match callable {{
                    FastDynCall::Op(op) => {{
                        if dargs.iter().any(|a| {{
                            matches!(
                                a,
                                FastDynLocal::Thunk {{ .. }}
                                    | FastDynLocal::FastThunk {{ .. }}
                                    | FastDynLocal::Call(
                                        FastDynCall::Lambda {{ .. }} | FastDynCall::LocalOp {{ .. }}
                                    )
                            )
                        }}) {{
                            return self.solve_op_dyn_with_dargs(st, op, &dargs, *span, cont);
                        }}
                        let mut fargs = Vec::with_capacity(dargs.len());
                        for a in &dargs {{
                            let fv = {{
                                let (sv, cache) = st.solver.split_sv_cache();
                                self.to_fast_val_dyn(ctx, bump, cache, a, &sv, false, *span, depth)?
                            }};
                            fargs.push(fv);
                        }}
                        let mut locals_slot = std::mem::take(&mut st.locals);
                        let r = self.dispatch_act_fast(st.solver, op, &fargs, *span, &mut |s| {{
                            let mut sub_st = FastDynActState {{
                                solver: s,
                                locals: std::mem::take(&mut locals_slot),
                            }};
                            let keep = cont(&mut sub_st);
                            locals_slot = sub_st.locals;
                            keep
                        }});
                        st.locals = locals_slot;
                        r
                    }}
                    FastDynCall::Lambda {{ params, body, captured }} => {{
                        if params.len() != dargs.len() {{
                            return Err(fast_type_err(*span, "LAMBDA argument count mismatch"));
                        }}
                        let mut sub = captured;
                        for (&p, a) in params.iter().zip(dargs) {{
                            sub.push((p, a));
                        }}
                        let mut outer = std::mem::replace(&mut st.locals, sub);
                        st.solver.depth += 1;
                        let r = self.solve_hir_dyn(st, body, &mut |st2| {{
                            std::mem::swap(&mut st2.locals, &mut outer);
                            let keep = cont(st2);
                            std::mem::swap(&mut st2.locals, &mut outer);
                            keep
                        }});
                        st.solver.depth -= 1;
                        st.locals = outer;
                        r
                    }}
                    FastDynCall::LocalOp {{
                        def,
                        captured,
                        siblings,
                        shared_memos: _,
                        shared_active,
                    }} => {{
                        if def.params.len() != dargs.len() {{
                            return Err(fast_type_err(*span, "Local argument count mismatch"));
                        }}
                        let base_captured = captured;
                        let mut sub = base_captured.clone();
                        if siblings.is_empty() {{
                            sub.push((
                                def.local,
                                FastDynLocal::Call(FastDynCall::LocalOp {{
                                    def,
                                    captured: base_captured,
                                    siblings: &[],
                                    shared_memos: None,
                                    shared_active: None,
                                }}),
                            ));
                        }} else {{
                            push_dyn_recursive_siblings(siblings, &base_captured, false, false, None, shared_active.as_ref(), &mut sub);
                        }}
                        for (p, a) in def.params.iter().zip(dargs) {{
                            sub.push((p.local, a));
                        }}
                        let mut outer = std::mem::replace(&mut st.locals, sub);
                        st.solver.depth += 1;
                        let r = self.solve_hir_dyn(st, &def.body, &mut |st2| {{
                            std::mem::swap(&mut st2.locals, &mut outer);
                            let keep = cont(st2);
                            std::mem::swap(&mut st2.locals, &mut outer);
                            keep
                        }});
                        st.solver.depth -= 1;
                        st.locals = outer;
                        r
                    }}
                    FastDynCall::FastClosure {{ id, captured }} => {{
                        let mut fargs = Vec::with_capacity(dargs.len());
                        for a in &dargs {{
                            let fv = {{
                                let (sv, cache) = st.solver.split_sv_cache();
                                self.to_fast_val_dyn(ctx, bump, cache, a, &sv, false, *span, depth)?
                            }};
                            fargs.push(fv);
                        }}
                        let mut locals_slot = std::mem::take(&mut st.locals);
                        let r = self.dispatch_closure_act(st.solver, id, captured, &fargs, *span, &mut |s| {{
                            let mut sub_st = FastDynActState {{
                                solver: s,
                                locals: std::mem::take(&mut locals_slot),
                            }};
                            let keep = cont(&mut sub_st);
                            locals_slot = sub_st.locals;
                            keep
                        }});
                        st.locals = locals_slot;
                        r
                    }}
                }}
            }}
            HirExpr::BinOp {{ op: BinOp::Eq, lhs, rhs, span }} => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                if let Some(var) = self.extract_fast_assign_var_dyn(ctx, st.solver.is_init, lhs, &st.locals, 0)
                    && !st.solver.is_bound(usize::from(var.0))
                {{
                    let val = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_hir_dyn(ctx, bump, cache, rhs, &sv, false, &mut st.locals, depth)?
                    }};
                    let mark = st.solver.mark();
                    st.solver.bind_var(var, val);
                    let res = cont(st);
                    st.solver.rollback(mark);
                    return res;
                }}
                if let Some(var) = self.extract_fast_assign_var_dyn(ctx, st.solver.is_init, rhs, &st.locals, 0)
                    && !st.solver.is_bound(usize::from(var.0))
                {{
                    let val = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_hir_dyn(ctx, bump, cache, lhs, &sv, false, &mut st.locals, depth)?
                    }};
                    let mark = st.solver.mark();
                    st.solver.bind_var(var, val);
                    let res = cont(st);
                    st.solver.rollback(mark);
                    return res;
                }}
                let ok = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                }};
                if ok {{
                    cont(st)
                }} else {{
                    Ok(true)
                }}
            }}
            HirExpr::BinOp {{ op: BinOp::In, lhs, rhs, span }} => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                if let Some(var) = self.extract_fast_assign_var_dyn(ctx, st.solver.is_init, lhs, &st.locals, 0)
                    && !st.solver.is_bound(usize::from(var.0))
                {{
                    let set_val = {{
                        let (sv, cache) = st.solver.split_sv_cache();
                        self.eval_hir_dyn(ctx, bump, cache, rhs, &sv, false, &mut st.locals, depth)?
                    }};
                    let elems = set_val.enumerate_slice(ctx.shapes(), bump, *span)?;
                    for &elem in elems {{
                        let mark = st.solver.mark();
                        st.solver.bind_var(var, elem);
                        let keep = cont(st);
                        st.solver.rollback(mark);
                        if !keep? {{
                            return Ok(false);
                        }}
                    }}
                    return Ok(true);
                }}
                let ok = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                }};
                if ok {{
                    cont(st)
                }} else {{
                    Ok(true)
                }}
            }}
            HirExpr::Unchanged(inner, span) => {{
                if st.solver.is_init {{
                    return Err(fast_overflow_err(*span, "UNCHANGED is invalid inside Init"));
                }}
                self.check_unchanged_no_prime_dyn(st.solver.ctx, inner, *span, st.solver.depth, &mut Vec::new())?;
                let mark = st.solver.mark();
                let ok = self.apply_unchanged_dyn(st.solver, inner, &mut st.locals, *span)?;
                let res = if ok {{ cont(st) }} else {{ Ok(true) }};
                st.solver.rollback(mark);
                res
            }}
            HirExpr::LocalVar {{ local, span }} => {{
                let found = st.locals.iter().rev().find(|(id, _)| id == local).map(|(_, v)| v.clone());
                match found {{
                    Some(FastDynLocal::Thunk {{
                        expr: te,
                        captured,
                        siblings,
                        active_slot,
                        in_prime: false,
                        memoize: false,
                        ..
                    }}) => {{
                        if st.solver.depth > MAX_RECURSION_DEPTH {{
                            return Err(fast_depth_err(*span));
                        }}
                        let _active_guard = if let Some((ref act, idx)) = active_slot {{
                            if act[idx].get() {{
                                return Err(fast_depth_err(*span));
                            }}
                            act[idx].set(true);
                            Some(FastDynActiveGuard(&act[idx]))
                        }} else {{
                            None
                        }};
                        let mut sub = captured.to_vec();
                        if !siblings.is_empty() {{
                            push_dyn_recursive_siblings(siblings, &captured, false, false, None, active_slot.as_ref().map(|(a, _)| a), &mut sub);
                        }}
                        let mut outer = std::mem::replace(&mut st.locals, sub);
                        st.solver.depth += 1;
                        let r = self.solve_hir_dyn(st, te, &mut |st2| {{
                            let _pause = active_slot.as_ref().map(|(act, idx)| {{
                                act[*idx].set(false);
                                FastDynPauseActive(&act[*idx])
                            }});
                            std::mem::swap(&mut st2.locals, &mut outer);
                            let keep = cont(st2);
                            std::mem::swap(&mut st2.locals, &mut outer);
                            keep
                        }});
                        st.solver.depth -= 1;
                        st.locals = outer;
                        return r;
                    }}
                    Some(FastDynLocal::FastThunk {{
                        id,
                        captured,
                        memo: None,
                        in_prime: false,
                    }}) => {{
                        let mut locals_slot = std::mem::take(&mut st.locals);
                        let r = self.dispatch_thunk_act(st.solver, id, captured, *span, &mut |s| {{
                            let mut sub_st = FastDynActState {{
                                solver: s,
                                locals: std::mem::take(&mut locals_slot),
                            }};
                            let keep = cont(&mut sub_st);
                            locals_slot = sub_st.locals;
                            keep
                        }});
                        st.locals = locals_slot;
                        return r;
                    }}
                    _ => {{}}
                }}
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                let ok = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, &mut st.locals, depth)?.as_bool(*span)?
                }};
                if ok {{
                    cont(st)
                }} else {{
                    Ok(true)
                }}
            }}
            _ => {{
                let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
                let sp = expr.span().unwrap_or_default();
                let ok = {{
                    let (sv, cache) = st.solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, &mut st.locals, depth)?.as_bool(sp)?
                }};
                if ok {{
                    cont(st)
                }} else {{
                    Ok(true)
                }}
            }}
        }}
    }}

    #[allow(dead_code)]
    fn check_unchanged_no_prime_dyn<'e>(
        &'e self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        expr: &'e HirExpr,
        span: Span,
        depth: usize,
        visited: &mut Vec<OpId>,
    ) -> EvalResult<()> {{
        if depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        match expr {{
            HirExpr::Prime(_, psp) | HirExpr::Unchanged(_, psp) => {{
                Err(fast_overflow_err(*psp, "Nested prime (`''`) is invalid"))
            }}
            HirExpr::Enabled(_, _) => Ok(()),
            HirExpr::OpCall {{ op, args, span: csp }} => {{
                for a in args {{
                    self.check_unchanged_no_prime_dyn(ctx, a, *csp, depth, visited)?;
                }}
                if args.is_empty() {{
                    let resolved = ctx.resolve_op(*op);
                    if visited.contains(&resolved) {{
                        return Err(fast_depth_err(*csp));
                    }}
                    if let Some(OpBody::Expr(inner)) = self.spec.ops.get(usize::from(resolved.0)).map(|d| &d.body) {{
                        visited.push(resolved);
                        let r = self.check_unchanged_no_prime_dyn(ctx, inner, *csp, depth + 1, visited);
                        visited.pop();
                        return r;
                    }}
                }}
                Ok(())
            }}
            _ => {{
                let mut err: Option<EvalError> = None;
                fast_visit_hir_children(expr, &mut |child| {{
                    if err.is_none()
                        && let Err(e) = self.check_unchanged_no_prime_dyn(ctx, child, span, depth, visited)
                    {{
                        err = Some(e);
                    }}
                }});
                match err {{
                    Some(e) => Err(e),
                    None => Ok(()),
                }}
            }}
        }}
    }}

    #[allow(dead_code)]
    fn check_unchanged_op_no_prime_dyn(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        op: OpId,
        span: Span,
        depth: usize,
    ) -> EvalResult<()> {{
        let resolved = ctx.resolve_op(op);
        let mut visited = vec![resolved];
        if let Some(OpBody::Expr(inner)) = self.spec.ops.get(usize::from(resolved.0)).map(|d| &d.body) {{
            self.check_unchanged_no_prime_dyn(ctx, inner, span, depth + 1, &mut visited)
        }} else {{
            Ok(())
        }}
    }}

    #[allow(dead_code)]
    fn apply_unchanged_op_dyn<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        op: OpId,
        span: Span,
    ) -> EvalResult<bool> {{
        if solver.depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        self.check_unchanged_op_no_prime_dyn(solver.ctx, op, span, solver.depth)?;
        let resolved = solver.ctx.resolve_op(op);
        if let OpBody::Expr(inner) = &self.spec.op(resolved).body {{
            solver.depth += 1;
            let r = self.apply_unchanged_dyn(solver, inner, &mut Vec::new(), span);
            solver.depth -= 1;
            return r;
        }}
        let (ctx, bump, depth) = (solver.ctx, solver.bump, solver.depth);
        let cur_v = {{
            let (sv, cache) = solver.split_sv_cache();
            self.dispatch_op_fast(ctx, bump, cache, resolved, &sv, false, &[], span, depth)?
        }};
        let nxt_v = {{
            let (sv, cache) = solver.split_sv_cache();
            self.dispatch_op_fast(ctx, bump, cache, resolved, &sv, true, &[], span, depth)?
        }};
        cur_v.tla_eq(nxt_v, ctx.shapes(), span)
    }}

    fn apply_unchanged_dyn<'e, 'r, 'c, 's, 'a>(
        &'e self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        expr: &'e HirExpr,
        locals: &mut Vec<(LocalId, FastDynLocal<'e, 'a>)>,
        span: Span,
    ) -> EvalResult<bool> {{
        if solver.depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        if let HirExpr::LocalVar {{ local, .. }} = expr {{
            let bound = locals.iter().rev().find(|(id, _)| id == local).map(|(_, v)| v.clone());
            match bound {{
                Some(FastDynLocal::Thunk {{ expr: inner, captured, siblings, active_slot, in_prime: false, .. }}) => {{
                    let _active_guard = if let Some((ref act, idx)) = active_slot {{
                        if act[idx].get() {{
                            return Err(fast_depth_err(span));
                        }}
                        act[idx].set(true);
                        Some(FastDynActiveGuard(&act[idx]))
                    }} else {{
                        None
                    }};
                    self.check_unchanged_no_prime_dyn(solver.ctx, inner, span, solver.depth + 1, &mut Vec::new())?;
                    let mut sub = captured.to_vec();
                    if !siblings.is_empty() {{
                        push_dyn_recursive_siblings(siblings, &captured, false, false, None, active_slot.as_ref().map(|(a, _)| a), &mut sub);
                    }}
                    solver.depth += 1;
                    let r = self.apply_unchanged_dyn(solver, inner, &mut sub, span);
                    solver.depth -= 1;
                    return r;
                }}
                Some(FastDynLocal::FastThunk {{ id, captured, in_prime: false, .. }}) => {{
                    let u_mark = solver.mark();
                    if let Some(ok) = self.fast_thunk_unchanged(solver, id, captured, solver.depth) {{
                        return Ok(ok);
                    }}
                    solver.rollback(u_mark);
                }}
                _ => {{}}
            }}
        }}
        match expr {{
            HirExpr::StateVar {{ var, .. }} => Ok(solver.unchanged_var(*var)),
            HirExpr::Tuple(items, tsp) => {{
                for it in items {{
                    if !self.apply_unchanged_dyn(solver, it, locals, *tsp)? {{
                        return Ok(false);
                    }}
                }}
                Ok(true)
            }}
            HirExpr::OpCall {{ op, args, span: csp }} if args.is_empty() => {{
                let resolved = solver.ctx.resolve_op(*op);
                if let OpBody::Expr(inner) = &self.spec.op(resolved).body {{
                    solver.depth += 1;
                    let r = self.apply_unchanged_dyn(solver, inner, &mut Vec::new(), *csp);
                    solver.depth -= 1;
                    return r;
                }}
                let (ctx, bump, depth) = (solver.ctx, solver.bump, solver.depth);
                let cur_v = {{
                    let (sv, cache) = solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, locals, depth)?
                }};
                let nxt_v = {{
                    let (sv, cache) = solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, true, locals, depth)?
                }};
                cur_v.tla_eq(nxt_v, ctx.shapes(), *csp)
            }}
            _ => {{
                let (ctx, bump, depth) = (solver.ctx, solver.bump, solver.depth);
                let cur_v = {{
                    let (sv, cache) = solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, false, locals, depth)?
                }};
                let nxt_v = {{
                    let (sv, cache) = solver.split_sv_cache();
                    self.eval_hir_dyn(ctx, bump, cache, expr, &sv, true, locals, depth)?
                }};
                cur_v.tla_eq(nxt_v, ctx.shapes(), span)
            }}
        }}
    }}

    #[cold]
    #[inline(never)]
    fn solve_conj_dyn<'e, 'r, 'c, 's, 'a>(
        &'e self,
        st: &mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>,
        items: &'e [HirExpr],
        idx: usize,
        cont: &mut (dyn FnMut(&mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        if idx == items.len() {{
            return cont(st);
        }}
        self.solve_hir_dyn(st, &items[idx], &mut |st2| {{
            self.solve_conj_dyn(st2, items, idx + 1, cont)
        }})
    }}

    #[cold]
    #[inline(never)]
    fn solve_exists_dyn<'e, 'r, 'c, 's, 'a>(
        &'e self,
        st: &mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>,
        binders: &'e [Binder],
        idx: usize,
        body: &'e HirExpr,
        cont: &mut (dyn FnMut(&mut FastDynActState<'_, 'e, 'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        if idx == binders.len() {{
            return self.solve_hir_dyn(st, body, cont);
        }}
        let b = &binders[idx];
        let (ctx, bump, depth) = (st.solver.ctx, st.solver.bump, st.solver.depth);
        let set_val = {{
            let (sv, cache) = st.solver.split_sv_cache();
            self.eval_hir_dyn(ctx, bump, cache, &b.set, &sv, false, &mut st.locals, depth)?
        }};
        let elems = set_val.enumerate_slice(ctx.shapes(), bump, b.span)?;
        for &elem in elems {{
            let saved = st.locals.len();
            let mark = st.solver.mark();
            dyn_bind_pattern(&b.pattern, elem, b.span, &mut st.locals)?;
            let keep = self.solve_exists_dyn(st, binders, idx + 1, body, cont);
            st.solver.rollback(mark);
            st.locals.truncate(saved);
            if !keep? {{
                return Ok(false);
            }}
        }}
        Ok(true)
    }}
    #[allow(dead_code)]
    #[allow(clippy::only_used_in_recursion)]
    fn resolve_state_var_dyn(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        expr: &HirExpr,
        locals: &[(LocalId, FastDynLocal<'_, '_>)],
        depth: usize,
    ) -> Option<VarId> {{
        if depth > MAX_RECURSION_DEPTH {{
            return None;
        }}
        match expr {{
            HirExpr::StateVar {{ var, .. }} => Some(*var),
            HirExpr::OpCall {{ op, args, .. }} if args.is_empty() => {{
                let resolved = ctx.resolve_op(*op);
                if let OpBody::Expr(inner) = &self.spec.op(resolved).body {{
                    self.resolve_state_var_dyn(ctx, inner, &[], depth + 1)
                }} else {{
                    None
                }}
            }}
            HirExpr::LocalVar {{ local, .. }} => {{
                match locals.iter().rev().find(|(id, _)| id == local).map(|(_, v)| v) {{
                    Some(FastDynLocal::Thunk {{ expr: inner, captured, siblings, active_slot, in_prime: false, .. }}) => {{
                        let _active_guard = if let Some((act, idx)) = active_slot {{
                            if act[*idx].get() {{
                                return None;
                            }}
                            act[*idx].set(true);
                            Some(FastDynActiveGuard(&act[*idx]))
                        }} else {{
                            None
                        }};
                        if siblings.is_empty() {{
                            self.resolve_state_var_dyn(ctx, inner, captured, depth + 1)
                        }} else {{
                            let mut sub = captured.to_vec();
                            push_dyn_recursive_siblings(siblings, captured, false, false, None, active_slot.as_ref().map(|(a, _)| a), &mut sub);
                            self.resolve_state_var_dyn(ctx, inner, &sub, depth + 1)
                        }}
                    }}
                    Some(FastDynLocal::FastThunk {{ id, captured, in_prime: false, .. }}) => {{
                        match self.fast_thunk_var(*id, captured, 0) {{
                            Some((v, false)) => Some(v),
                            _ => None,
                        }}
                    }}
                    _ => None,
                }}
            }}
            _ => None,
        }}
    }}

    #[allow(dead_code)]
    #[allow(clippy::only_used_in_recursion)]
    fn extract_fast_assign_var_dyn(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        is_init: bool,
        expr: &HirExpr,
        locals: &[(LocalId, FastDynLocal<'_, '_>)],
        depth: usize,
    ) -> Option<VarId> {{
        if depth > MAX_RECURSION_DEPTH {{
            return None;
        }}
        if is_init {{
            self.resolve_state_var_dyn(ctx, expr, locals, depth)
        }} else {{
            match expr {{
                HirExpr::Prime(inner, _) => self.resolve_state_var_dyn(ctx, inner, locals, depth),
                HirExpr::OpCall {{ op, args, .. }} if args.is_empty() => {{
                    let resolved = ctx.resolve_op(*op);
                    if let OpBody::Expr(inner) = &self.spec.op(resolved).body {{
                        self.extract_fast_assign_var_dyn(ctx, false, inner, &[], depth + 1)
                    }} else {{
                        None
                    }}
                }}
                HirExpr::LocalVar {{ local, .. }} => {{
                    match locals.iter().rev().find(|(id, _)| id == local).map(|(_, v)| v) {{
                        Some(FastDynLocal::Thunk {{ expr: inner, captured, siblings, active_slot, in_prime, .. }}) => {{
                            let _active_guard = if let Some((act, idx)) = active_slot {{
                                if act[*idx].get() {{
                                    return None;
                                }}
                                act[*idx].set(true);
                                Some(FastDynActiveGuard(&act[*idx]))
                            }} else {{
                                None
                            }};
                            if siblings.is_empty() {{
                                if *in_prime {{
                                    self.resolve_state_var_dyn(ctx, inner, captured, depth + 1)
                                }} else {{
                                    self.extract_fast_assign_var_dyn(ctx, false, inner, captured, depth + 1)
                                }}
                            }} else {{
                                let mut sub = captured.to_vec();
                                push_dyn_recursive_siblings(siblings, captured, false, false, None, active_slot.as_ref().map(|(a, _)| a), &mut sub);
                                if *in_prime {{
                                    self.resolve_state_var_dyn(ctx, inner, &sub, depth + 1)
                                }} else {{
                                    self.extract_fast_assign_var_dyn(ctx, false, inner, &sub, depth + 1)
                                }}
                            }}
                        }}
                        Some(FastDynLocal::FastThunk {{ id, captured, in_prime, .. }}) => {{
                            match self.fast_thunk_var(*id, captured, 0) {{
                                Some((v, inner_p)) if *in_prime != inner_p => Some(v),
                                _ => None,
                            }}
                        }}
                        _ => None,
                    }}
                }}
                _ => None,
            }}
        }}
    }}
}}

#[allow(dead_code)]
#[inline]
fn infer_fast_action_label(
    spec: &CompiledSpec,
    ctx: &eistla_runtime::FastEvalCtx<'_>,
    expr: &HirExpr,
) -> Option<(&'static str, Span)> {{
    match expr {{
        HirExpr::OpCall {{ op, .. }} => {{
            let resolved = ctx.resolve_op(*op);
            let def = spec.op(resolved);
            if def.level == OpLevel::Action {{
                fast_op_name_span(resolved)
            }} else {{
                None
            }}
        }}
        HirExpr::Exists {{ body, .. }} | HirExpr::Let {{ body, .. }} => {{
            infer_fast_action_label(spec, ctx, body)
        }}
        HirExpr::And(items, _) => items.iter().find_map(|e| infer_fast_action_label(spec, ctx, e)),
        _ => None,
    }}
}}

#[allow(dead_code)]
#[inline]
fn eval_binop_aval<'a>(
    op: BinOp,
    l: eistla_ir::AVal<'a>,
    r: eistla_ir::AVal<'a>,
    shapes: &eistla_ir::aval::ShapeTable,
    bump: &'a eistla_ir::Bump,
    span: Span,
) -> EvalResult<eistla_ir::AVal<'a>> {{
    match op {{
        BinOp::Eq => l.tla_eq(r, shapes, span).map(eistla_ir::AVal::bool_val),
        BinOp::Neq => l.tla_eq(r, shapes, span).map(|b| eistla_ir::AVal::bool_val(!b)),
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {{
            let a = l.as_int(span)?;
            let b = r.as_int(span)?;
            let res = match op {{
                BinOp::Lt => a < b,
                BinOp::Le => a <= b,
                BinOp::Gt => a > b,
                BinOp::Ge => a >= b,
                _ => unreachable!(),
            }};
            Ok(eistla_ir::AVal::bool_val(res))
        }}
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow => {{
            let a = l.as_int(span)?;
            let b = r.as_int(span)?;
            let res = match op {{
                BinOp::Add => a.checked_add(b).ok_or_else(|| fast_overflow_err(span, "Integer overflow in addition"))?,
                BinOp::Sub => a.checked_sub(b).ok_or_else(|| fast_overflow_err(span, "Integer overflow in subtraction"))?,
                BinOp::Mul => a.checked_mul(b).ok_or_else(|| fast_overflow_err(span, "Integer overflow in multiplication"))?,
                BinOp::IntDiv => floor_div(a, b, span)?,
                BinOp::Mod => tla_mod(a, b, span)?,
                BinOp::Pow => fast_pow(a, b, span)?,
                _ => unreachable!(),
            }};
            Ok(eistla_ir::AVal::int(res))
        }}
        BinOp::Range => {{
            let lo = l.as_int(span)?;
            let hi = r.as_int(span)?;
            Ok(eistla_ir::AVal::make_int_range(lo, hi, bump))
        }}
        BinOp::In => Ok(eistla_ir::AVal::bool_val(r.contains_fast(l, shapes, bump, span)?)),
        BinOp::NotIn => Ok(eistla_ir::AVal::bool_val(!r.contains_fast(l, shapes, bump, span)?)),
        BinOp::Subseteq => Ok(eistla_ir::AVal::bool_val(l.is_subset_of(r, shapes, bump, span)?)),
        BinOp::Union => l.union(r, shapes, bump, span),
        BinOp::Intersect => l.intersect(r, shapes, bump, span),
        BinOp::SetDiff => l.set_diff(r, shapes, bump, span),
        BinOp::Concat => l.seq_concat(r, bump, span),
        BinOp::MapTo => eistla_ir::AVal::make_func(&[(l, r)], shapes, bump, span),
        BinOp::FuncCombine => l.func_combine(r, shapes, bump, span),
    }}
}}
"#
        );
    }

    // -----------------------------------------------------------------------
    // Fast Closure Functions (value + thunk + action)
    // -----------------------------------------------------------------------

    fn closure_may_bind_vars(&self, c: &OwnedClosure<'_>) -> bool {
        let mut probe_env = LocalEnv::new();
        for &cap_id in &c.captured {
            probe_env.bind_fastval(cap_id, String::new());
        }
        for &pid in &c.params {
            probe_env.bind_fastval(pid, String::new());
        }
        if let Some(self_id) = c.self_local {
            probe_env.bind_fastval(self_id, String::new());
        }
        for &(sib_lid, _) in &c.sibling_closures {
            probe_env.bind_fastval(sib_lid, String::new());
        }
        self.expr_may_bind_vars(c.body, &probe_env)
    }

    fn emit_lazy_ops_and_closures(&mut self) {
        let mut lazy_idx = 0usize;
        let mut closure_idx = 0usize;
        while lazy_idx < self.lazy_op_queue.len() || closure_idx < self.closure_queue.len() {
            while lazy_idx < self.lazy_op_queue.len() {
                let op_id = self.lazy_op_queue[lazy_idx];
                lazy_idx += 1;
                self.emit_one_lazy_fast_op(op_id);
            }
            while closure_idx < self.closure_queue.len() {
                let cid = self.closure_queue[closure_idx];
                closure_idx += 1;
                self.emit_one_fast_closure_fn(cid);
            }
        }
    }

    fn emit_one_lazy_fast_op(&mut self, op_id: OpId) {
        let op = self.spec.op(op_id);
        let OpBody::Expr(expr) = &op.body else {
            return;
        };
        let sname = self.struct_name;
        let idx = usize::from(op.id.0);
        let bucket = Self::cgu_bucket(idx);
        let fname = Self::fn_name_op_lazy(op);
        let ast_size = self.analysis.op_ast_size[idx];
        let inline_attr =
            if !op.is_recursive && !self.analysis.op_can_recurse[idx] && ast_size <= 24 {
                "#[inline]\n"
            } else {
                ""
            };
        self.with_cgu_bucket(bucket, |this| {
            let _ = writeln!(
                this.out,
                "{inline_attr}#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
            );
            let _ = writeln!(this.out, "pub(super) fn {fname}<'a>(");
            let _ = writeln!(this.out, "    eval: &{sname},");
            let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
            let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
            let _ = writeln!(
                this.out,
                "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
            );
            let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
            let _ = writeln!(this.out, "    in_prime: bool,");
            for p in &op.params {
                let _ = writeln!(this.out, "    l_{}: FastVal<'a>,", p.local.0);
            }
            let _ = writeln!(this.out, "    span: Span,");
            let _ = writeln!(this.out, "    depth: usize,");
            let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");
            let _ = writeln!(
                this.out,
                "    if depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
            );
            let mut env = LocalEnv::new();
            for p in &op.params {
                env.bind_fastval(p.local, format!("l_{}", p.local.0));
            }
            for &(hptr, hslot) in &this.analysis.param_indep_hoists[idx] {
                env.memo0_hoists.insert(hptr, (hslot, op.id));
            }
            let res_var = this.emit_aval_expr(
                expr,
                &mut env,
                EvalMode::Pure {
                    sv: "sv",
                    in_prime: "in_prime",
                },
                "cache.as_deref_mut()",
                "depth",
                "    ",
            );
            let _ = writeln!(this.out, "    Ok({res_var})");
            let _ = writeln!(this.out, "}}\n");
        });
    }

    fn emit_one_fast_closure_fn(&mut self, cid: usize) {
        let sname = self.struct_name;
        let c = self.closures[cid].clone();
        let bucket = Self::cgu_bucket(cid);
        self.with_cgu_bucket(bucket, |this| {
            let _ = writeln!(
                this.out,
                "#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
            );
            let _ = writeln!(this.out, "pub(super) fn fast_closure_{cid}<'a>(");
            let _ = writeln!(this.out, "    eval: &{sname},");
            let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
            let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
            let _ = writeln!(
                this.out,
                "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
            );
            let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
            let _ = writeln!(this.out, "    in_prime: bool,");
            let _ = writeln!(this.out, "    captured: &'a [(LocalId, FastVal<'a>)],");
            let _ = writeln!(this.out, "    args: &[FastVal<'a>],");
            let _ = writeln!(this.out, "    span: Span,");
            let _ = writeln!(this.out, "    depth: usize,");
            let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");
            if c.is_thunk {
                let _ = writeln!(
                    this.out,
                    "    if !args.is_empty() {{ return Err(fast_type_err(span, \"Expected 0 arguments\")); }}"
                );
            } else {
                let _ = writeln!(
                    this.out,
                    "    if args.len() != {} {{ return Err(fast_type_err(span, \"Closure argument count mismatch\")); }}",
                    c.params.len()
                );
            }
            let _ = writeln!(
                this.out,
                "    if depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
            );

            let mut env = LocalEnv::new();
            for (idx, &cap_id) in c.captured.iter().enumerate() {
                let vname = format!("_cap_{idx}");
                let _ = writeln!(
                    this.out,
                    "    let {vname} = captured.iter().rev().find(|(id, _)| *id == LocalId({})).map(|(_, v)| *v).ok_or_else(|| fast_overflow_err(span, \"Missing captured local\"))?;",
                    cap_id.0
                );
                env.bind_fastval(cap_id, vname);
            }
            if c.sibling_closures.is_empty() {
                if let Some(self_id) = c.self_local {
                    env.bind_fastval(
                        self_id,
                        format!("FastVal::Callable(FastCallable::Closure {{ id: {cid}, captured }})"),
                    );
                }
            } else {
                for &(sib_lid, sib_cid) in &c.sibling_closures {
                    this.mark_closure_used(sib_cid);
                    env.bind_fastval(
                        sib_lid,
                        format!(
                            "FastVal::Callable(FastCallable::Closure {{ id: {sib_cid}, captured }})"
                        ),
                    );
                }
            }
            for (i, &pid) in c.params.iter().enumerate() {
                let pname = format!("_p_{i}");
                let _ = writeln!(this.out, "    let {pname} = args[{i}];");
                env.bind_fastval(pid, pname);
            }

            let res_var = this.emit_aval_expr(
                c.body,
                &mut env,
                EvalMode::Pure {
                    sv: "sv",
                    in_prime: "in_prime",
                },
                "cache.as_deref_mut()",
                "depth",
                "    ",
            );
            let _ = writeln!(this.out, "    Ok({res_var})");
            let _ = writeln!(this.out, "}}\n");

            let may_bind = this.closure_may_bind_vars(&c);
            if !c.is_thunk || may_bind {
                this.emit_fast_closure_act_fn(cid, &c, may_bind);
            }
        });
    }

    fn emit_fast_closure_act_fn(&mut self, cid: usize, c: &OwnedClosure<'a>, may_bind: bool) {
        let _ = writeln!(
            self.out,
            "#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
        );
        let _ = writeln!(
            self.out,
            "pub(super) fn fast_closure_act_{cid}<'r, 'c, 's, 'a>("
        );
        let _ = writeln!(self.out, "    solver: &mut FastActSolver<'r, 'c, 's, 'a>,");
        let _ = writeln!(self.out, "    captured: &'a [(LocalId, FastVal<'a>)],");
        let _ = writeln!(self.out, "    args: &[FastVal<'a>],");
        let _ = writeln!(self.out, "    span: Span,");
        let _ = writeln!(
            self.out,
            "    cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),"
        );
        let _ = writeln!(self.out, ") -> EvalResult<bool> {{");
        let _ = writeln!(
            self.out,
            "    if args.len() != {} {{ return Err(fast_type_err(span, \"Closure argument count mismatch\")); }}",
            c.params.len()
        );
        let _ = writeln!(
            self.out,
            "    if solver.depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
        );
        if may_bind {
            let mut aenv = LocalEnv::new();
            for (idx, &cap_id) in c.captured.iter().enumerate() {
                let vname = format!("_acap_{idx}");
                let _ = writeln!(
                    self.out,
                    "    let {vname} = captured.iter().rev().find(|(id, _)| *id == LocalId({})).map(|(_, v)| *v).ok_or_else(|| fast_overflow_err(span, \"Missing captured local\"))?;",
                    cap_id.0
                );
                aenv.bind_fastval(cap_id, vname);
            }
            if !c.sibling_closures.is_empty() {
                for &(sib_lid, sib_cid) in &c.sibling_closures {
                    self.mark_closure_used(sib_cid);
                    aenv.bind_fastval(
                        sib_lid,
                        format!(
                            "FastVal::Callable(FastCallable::Closure {{ id: {sib_cid}, captured }})"
                        ),
                    );
                }
            } else if let Some(self_id) = c.self_local {
                aenv.bind_fastval(
                    self_id,
                    format!("FastVal::Callable(FastCallable::Closure {{ id: {cid}, captured }})"),
                );
            }
            for (i, &pid) in c.params.iter().enumerate() {
                let pname = format!("_ap_{i}");
                let _ = writeln!(self.out, "    let {pname} = args[{i}];");
                aenv.bind_fastval(pid, pname);
            }
            let _ = writeln!(self.out, "    solver.depth += 1;");
            let _ = writeln!(self.out, "    let _res = (|| -> EvalResult<bool> {{");
            self.emit_act_expr(c.body, "solver", &mut aenv, "cont(solver)", "        ");
            let _ = writeln!(self.out, "    }})();");
            let _ = writeln!(self.out, "    solver.depth -= 1;");
            let _ = writeln!(self.out, "    _res");
        } else {
            let _ = writeln!(
                self.out,
                "    let (_eval, _ctx, _bump, _d) = (solver.eval, solver.ctx, solver.bump, solver.depth);"
            );
            let _ = writeln!(
                self.out,
                "    let _ok = {{ let (_sv, _ca) = solver.split_sv_cache(); fast_closure_{cid}(_eval, _ctx, _bump, _ca, &_sv, false, captured, args, {}, _d + 1)?.as_bool(span)? }};",
                span_expr(c.span)
            );
            let _ = writeln!(
                self.out,
                "    if _ok {{ cont(solver) }} else {{ Ok(true) }}"
            );
        }
        let _ = writeln!(self.out, "}}\n");
    }

    fn emit_fast_op_var_fn(&mut self) {
        let _ = writeln!(
            self.out,
            r"
    #[allow(dead_code, unused_variables, clippy::only_used_in_recursion, clippy::match_single_binding)]
    fn fast_op_var(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        op: OpId,
        depth: usize,
    ) -> Option<(VarId, bool)> {{
        if depth > MAX_RECURSION_DEPTH {{
            return None;
        }}
        match ctx.resolve_op(op) {{"
        );
        for d in &self.spec.ops {
            if !d.params.is_empty() {
                continue;
            }
            let OpBody::Expr(body) = &d.body else {
                continue;
            };
            match body {
                HirExpr::StateVar { var, .. } => {
                    let _ = writeln!(
                        self.out,
                        "            OpId({}) => Some((VarId({}), false)),",
                        d.id.0, var.0
                    );
                }
                HirExpr::Prime(inner, _) => match inner.as_ref() {
                    HirExpr::StateVar { var, .. } => {
                        let _ = writeln!(
                            self.out,
                            "            OpId({}) => Some((VarId({}), true)),",
                            d.id.0, var.0
                        );
                    }
                    HirExpr::OpCall {
                        op: inner_op, args, ..
                    } if args.is_empty() => {
                        let _ = writeln!(
                            self.out,
                            "            OpId({}) => match self.fast_op_var(ctx, OpId({}), depth + 1) {{ Some((v, false)) => Some((v, true)), _ => None }},",
                            d.id.0, inner_op.0
                        );
                    }
                    _ => {}
                },
                HirExpr::OpCall {
                    op: inner_op, args, ..
                } if args.is_empty() => {
                    let _ = writeln!(
                        self.out,
                        "            OpId({}) => self.fast_op_var(ctx, OpId({}), depth + 1),",
                        d.id.0, inner_op.0
                    );
                }
                _ => {}
            }
        }
        let _ = writeln!(
            self.out,
            r"            _ => None,
        }}
    }}"
        );
    }

    #[allow(clippy::too_many_lines)]
    fn emit_fast_closure_dispatch(&mut self) {
        let sname = self.struct_name;
        let mut emitted = self.closure_queue.clone();
        emitted.sort_unstable();

        let _ = writeln!(
            self.out,
            r"
impl {sname} {{
    #[inline]
    #[allow(dead_code, clippy::too_many_arguments)]
    fn resolve_fast_val<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        val: FastVal<'a>,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        match val {{
            FastVal::Val(v) => Ok(v),
            FastVal::Thunk {{ id, captured, memo, in_prime: tip }} => {{
                let eff_in_prime = in_prime || tip;
                let can_memo = !eff_in_prime && sv.has_complete_cur();
                if can_memo
                    && let Some(cell) = memo
                    && let Some(cached) = cell.get()
                {{
                    return Ok(cached);
                }}
                let v = match id {{"
        );
        for &cid in &emitted {
            if self.closures[cid].is_thunk {
                let b = Self::cgu_bucket(cid);
                let _ = writeln!(
                    self.out,
                    "                    {cid} => cgu_{b}::fast_closure_{cid}(self, ctx, bump, cache, sv, eff_in_prime, captured, &[], span, depth + 1)?,"
                );
            }
        }
        let _ = writeln!(
            self.out,
            r#"                    _ => return Err(fast_overflow_err(span, "Unknown thunk closure id")),
                }};
                if can_memo
                    && let Some(cell) = memo
                {{
                    cell.set(Some(v));
                }}
                Ok(v)
            }},
            FastVal::Callable(_) => Err(fast_type_err(span, "Higher-order operator parameter used as a value")),
        }}
    }}

    #[allow(dead_code, unused_variables, clippy::only_used_in_recursion, clippy::match_single_binding)]
    fn fast_thunk_var(
        &self,
        id: usize,
        captured: &[(LocalId, FastVal<'_>)],
        depth: usize,
    ) -> Option<(VarId, bool)> {{
        if depth > MAX_RECURSION_DEPTH {{
            return None;
        }}
        match id {{"#
        );
        for &cid in &emitted {
            if !self.closures[cid].is_thunk {
                continue;
            }
            match self.closures[cid].body {
                HirExpr::StateVar { var, .. } => {
                    let _ = writeln!(
                        self.out,
                        "            {cid} => Some((VarId({}), false)),",
                        var.0
                    );
                }
                HirExpr::Prime(inner, _) => match inner.as_ref() {
                    HirExpr::StateVar { var, .. } => {
                        let _ = writeln!(
                            self.out,
                            "            {cid} => Some((VarId({}), true)),",
                            var.0
                        );
                    }
                    HirExpr::LocalVar { local, .. } => {
                        let _ = writeln!(
                            self.out,
                            "            {cid} => captured.iter().rev().find_map(|(k, v)| if k.0 == {} {{ if let FastVal::Thunk {{ id, captured, in_prime: false, .. }} = v {{ if let Some((var, false)) = self.fast_thunk_var(*id, captured, depth + 1) {{ Some((var, true)) }} else {{ None }} }} else {{ None }} }} else {{ None }}),",
                            local.0
                        );
                    }
                    _ => {}
                },
                HirExpr::LocalVar { local, .. } => {
                    let _ = writeln!(
                        self.out,
                        "            {cid} => captured.iter().rev().find_map(|(k, v)| if k.0 == {} {{ if let FastVal::Thunk {{ id, captured, in_prime: tip, .. }} = v {{ let (var, inner_p) = self.fast_thunk_var(*id, captured, depth + 1)?; if *tip && inner_p {{ None }} else {{ Some((var, *tip || inner_p)) }} }} else {{ None }} }} else {{ None }}),",
                        local.0
                    );
                }
                _ => {}
            }
        }
        let _ = writeln!(
            self.out,
            r"            _ => None,
        }}
    }}"
        );
        self.emit_fast_op_var_fn();
        let _ = writeln!(
            self.out,
            r"
    #[allow(dead_code, unused_variables, clippy::only_used_in_recursion, clippy::match_single_binding)]
    fn fast_thunk_unchanged<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
        depth: usize,
    ) -> Option<bool> {{
        if depth > MAX_RECURSION_DEPTH {{
            return None;
        }}
        match id {{"
        );
        for &cid in &emitted {
            if self.closures[cid].is_thunk
                && let Some(expr_str) = emit_thunk_unchanged_expr(self.closures[cid].body)
            {
                let _ = writeln!(self.out, "            {cid} => Some({expr_str}),");
            }
        }
        let _ = writeln!(
            self.out,
            r"            _ => None,
        }}
    }}

    #[allow(dead_code, clippy::match_single_binding)]
    const fn closure_arity(id: usize) -> Option<usize> {{
        match id {{"
        );
        for &cid in &emitted {
            if !self.closures[cid].is_thunk {
                let _ = writeln!(
                    self.out,
                    "            {cid} => Some({}),",
                    self.closures[cid].params.len()
                );
            }
        }
        let _ = writeln!(
            self.out,
            r"            _ => None,
        }}
    }}

    #[allow(dead_code)]
    fn callable_arity(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        callable: FastCallable<'_>,
    ) -> Option<usize> {{
        match callable {{
            FastCallable::Op(op) => self
                .spec
                .ops
                .get(usize::from(ctx.resolve_op(op).0))
                .map(|d| d.params.len()),
            FastCallable::Closure {{ id, .. }} => Self::closure_arity(id),
        }}
    }}

    #[allow(dead_code)]
    fn dyn_callable_arity(
        &self,
        ctx: &eistla_runtime::FastEvalCtx<'_>,
        callable: &FastDynCall<'_, '_>,
    ) -> Option<usize> {{
        match callable {{
            FastDynCall::Op(op) => self
                .spec
                .ops
                .get(usize::from(ctx.resolve_op(*op).0))
                .map(|d| d.params.len()),
            FastDynCall::FastClosure {{ id, .. }} => Self::closure_arity(*id),
            FastDynCall::Lambda {{ params, .. }} => Some(params.len()),
            FastDynCall::LocalOp {{ def, .. }} => Some(def.params.len()),
        }}
    }}

    #[allow(dead_code, clippy::too_many_arguments)]
    fn invoke_callable_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        callable: FastCallable<'a>,
        args: &[FastVal<'a>],
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        match callable {{
            FastCallable::Op(op) => {{
                self.dispatch_op_fast(ctx, bump, cache, op, sv, in_prime, args, span, depth)
            }}
            FastCallable::Closure {{ id, captured }} => match id {{"
        );
        for &cid in &emitted {
            let b = Self::cgu_bucket(cid);
            let _ = writeln!(
                self.out,
                "                {cid} => cgu_{b}::fast_closure_{cid}(self, ctx, bump, cache, sv, in_prime, captured, args, span, depth + 1),"
            );
        }
        let _ = writeln!(
            self.out,
            r#"                _ => Err(fast_overflow_err(span, "Unknown closure id")),
            }},
        }}
    }}

    #[allow(dead_code, clippy::too_many_arguments)]
    fn dispatch_closure_act<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
        args: &[FastVal<'a>],
        span: Span,
        cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        match id {{"#
        );
        for &cid in &emitted {
            if !self.closures[cid].is_thunk {
                let b = Self::cgu_bucket(cid);
                let _ = writeln!(
                    self.out,
                    "            {cid} => cgu_{b}::fast_closure_act_{cid}(solver, captured, args, span, cont),"
                );
            }
        }
        let _ = writeln!(
            self.out,
            r#"            _ => Err(fast_overflow_err(span, "Unknown action closure id")),
        }}
    }}

    #[allow(dead_code, clippy::too_many_arguments, clippy::match_single_binding)]
    fn dispatch_thunk_act<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        id: usize,
        captured: &'a [(LocalId, FastVal<'a>)],
        span: Span,
        cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        match id {{"#
        );
        for &cid in &emitted {
            if self.closures[cid].is_thunk && self.closure_may_bind_vars(&self.closures[cid]) {
                let b = Self::cgu_bucket(cid);
                let _ = writeln!(
                    self.out,
                    "            {cid} => cgu_{b}::fast_closure_act_{cid}(solver, captured, &[], span, cont),"
                );
            }
        }
        let _ = writeln!(
            self.out,
            r"            _ => {{
                let _ok = {{
                    let (_ctx, _bump, _d) = (solver.ctx, solver.bump, solver.depth);
                    let (_sv, _ca) = solver.split_sv_cache();
                    self.resolve_fast_val(
                        _ctx,
                        _bump,
                        _ca,
                        FastVal::Thunk {{ id, captured, memo: None, in_prime: false }},
                        &_sv,
                        false,
                        span,
                        _d,
                    )?.as_bool(span)?
                }};
                if _ok {{ cont(solver) }} else {{ Ok(true) }}
            }},
        }}
    }}
}}"
        );
    }

    // -----------------------------------------------------------------------
    // Compiled Operators (fast_op_<id>_<name>)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_lines)]
    fn emit_fast_ops(&mut self) {
        let sname = self.struct_name;
        for op in &self.spec.ops {
            if !self.has_compiled_fast_op(op) {
                continue;
            }
            let idx = usize::from(op.id.0);
            let bucket = Self::cgu_bucket(idx);
            let fname = Self::fn_name_op(op);
            let first_order = op.params.iter().all(|p| p.arity == 0);
            let m0 = self.analysis.memo0_slot[idx];
            let m1 = self.analysis.memo1_slot[idx];
            let m2 = self.analysis.memo2_slot[idx];
            let ast_size = self.analysis.op_ast_size[idx];
            let inline_attr = if !op.is_recursive
                && !self.analysis.op_can_recurse[idx]
                && first_order
                && op.params.len() <= 2
                && ast_size <= 16
                && m0.is_none()
                && m1.is_none()
                && m2.is_none()
                && matches!(&op.body, OpBody::Expr(expr) if expr_is_tiny_inline_leaf(expr))
            {
                "#[inline(always)]\n#[allow(clippy::inline_always)]\n"
            } else if matches!(op.body, OpBody::Constant(_) | OpBody::Extern(_))
                || (ast_size <= 16
                    && !op.is_recursive
                    && m0.is_none()
                    && m1.is_none()
                    && m2.is_none())
            {
                "#[inline]\n"
            } else if ast_size > 120 {
                "#[inline(never)]\n"
            } else {
                ""
            };

            let masked_items = if op.params.is_empty()
                && op.level == OpLevel::State
                && !op.is_recursive
                && let OpBody::Expr(HirExpr::And(items, _)) = &op.body
                && (2..=64).contains(&items.len())
            {
                Some(items)
            } else {
                None
            };

            if let Some(items) = masked_items {
                let masked_fname = Self::fn_name_op_masked(op);
                let masked_path = Self::fn_path_op_masked(op);
                self.masked_inv_targets
                    .push((op.id.0, masked_path, escape_rust_str(&op.name)));
                self.with_cgu_bucket(bucket, |this| {
                    let _ = writeln!(
                        this.out,
                        "#[inline(never)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                    );
                    let _ = writeln!(this.out, "pub(super) fn {masked_fname}<'a>(");
                    let _ = writeln!(this.out, "    eval: &{sname},");
                    let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
                    let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
                    let _ = writeln!(
                        this.out,
                        "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
                    );
                    let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
                    let _ = writeln!(this.out, "    in_prime: bool,");
                    let _ = writeln!(this.out, "    conjunct_mask: u64,");
                    let _ = writeln!(this.out, "    span: Span,");
                    let _ = writeln!(this.out, "    depth: usize,");
                    let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");
                    let _ = writeln!(
                        this.out,
                        "    let _ = (eval, ctx, bump, &mut cache, sv, in_prime, span, depth);"
                    );
                    let _ = writeln!(
                        this.out,
                        "    if depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                    );
                    for (ci, item) in items.iter().enumerate() {
                        let _ = writeln!(
                            this.out,
                            "    if (conjunct_mask & (1u64 << {ci})) != 0 {{"
                        );
                        let mut c_env = LocalEnv::new();
                        let bv = this.emit_bool_expr(
                            item,
                            &mut c_env,
                            EvalMode::Pure {
                                sv: "sv",
                                in_prime: "in_prime",
                            },
                            "cache.as_deref_mut()",
                            "depth",
                            "        ",
                        );
                        let _ = writeln!(
                            this.out,
                            "        if !{bv} {{ return Ok(eistla_ir::AVal::bool_val(false)); }}"
                        );
                        let _ = writeln!(this.out, "    }}");
                    }
                    let _ = writeln!(this.out, "    Ok(eistla_ir::AVal::bool_val(true))");
                    let _ = writeln!(this.out, "}}\n");
                });
            }

            self.with_cgu_bucket(bucket, |this| {
                let _ = writeln!(
                    this.out,
                    "{inline_attr}#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                );
                let _ = writeln!(this.out, "pub(super) fn {fname}<'a>(");
                let _ = writeln!(this.out, "    eval: &{sname},");
                let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
                let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
                let _ = writeln!(
                    this.out,
                    "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
                );
                let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
                let _ = writeln!(this.out, "    in_prime: bool,");
                for p in &op.params {
                    if first_order {
                        let mut_kw = if this.analysis.rec_loop[idx].is_some() {
                            "mut "
                        } else {
                            ""
                        };
                        let _ = writeln!(this.out, "    {mut_kw}l_{}: eistla_ir::AVal<'a>,", p.local.0);
                    } else {
                        let _ = writeln!(this.out, "    l_{}: FastVal<'a>,", p.local.0);
                    }
                }
                let _ = writeln!(this.out, "    span: Span,");
                let _ = writeln!(this.out, "    depth: usize,");
                let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");

                if this.analysis.op_can_recurse[idx] {
                    let _ = writeln!(
                        this.out,
                        "    if depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                    );
                }
                let _ = writeln!(
                    this.out,
                    "    let resolved = ctx.resolve_op(OpId({}));",
                    op.id.0
                );
                let _ = writeln!(this.out, "    if resolved != OpId({}) {{", op.id.0);
                if op.params.is_empty() {
                    let _ = writeln!(
                        this.out,
                        "        return eval.dispatch_override_0(ctx, bump, cache, resolved, sv, in_prime, span, depth);"
                    );
                } else if first_order && op.params.len() == 1 {
                    let _ = writeln!(
                        this.out,
                        "        return eval.dispatch_override_1(ctx, bump, cache, resolved, sv, in_prime, l_{}, span, depth);",
                        op.params[0].local.0
                    );
                } else if first_order && op.params.len() == 2 {
                    let _ = writeln!(
                        this.out,
                        "        return eval.dispatch_override_2(ctx, bump, cache, resolved, sv, in_prime, l_{}, l_{}, span, depth);",
                        op.params[0].local.0, op.params[1].local.0
                    );
                } else {
                    let _ = write!(this.out, "        let _ov_args = [");
                    for p in &op.params {
                        if first_order {
                            let _ = write!(this.out, "FastVal::Val(l_{}), ", p.local.0);
                        } else {
                            let _ = write!(this.out, "l_{}, ", p.local.0);
                        }
                    }
                    let _ = writeln!(this.out, "];");
                    let _ = writeln!(
                        this.out,
                        "        return eval.dispatch_op_fast(ctx, bump, cache, resolved, sv, in_prime, &_ov_args, span, depth);"
                    );
                }
                let _ = writeln!(this.out, "    }}");

                match &op.body {
                    OpBody::Constant(cid) => {
                        if op.params.is_empty() {
                            let _ = writeln!(
                                this.out,
                                "    ctx.const_aval(ConstId({})).ok_or_else(|| EvalError::new(EvalErrorKind::ConfigError {{ message: format!(\"Constant `{{}}` is not assigned a value\", eval.spec.op(OpId({})).name) }}, span))",
                                cid.0, op.id.0
                            );
                        } else {
                            let _ = writeln!(
                                this.out,
                                "    Err(EvalError::new(EvalErrorKind::ConfigError {{ message: format!(\"Higher-order constant `{{}}` must be overridden with `<-`\", eval.spec.op(OpId({})).name) }}, span))",
                                op.id.0
                            );
                        }
                    }
                    OpBody::Extern(eid) => {
                        let _ = writeln!(
                            this.out,
                            "    ctx.extern_aval(ExternId({})).ok_or_else(|| EvalError::new(EvalErrorKind::EvalFailure {{ message: format!(\"Extern symbol `{{}}` is not bound\", eval.spec.op(OpId({})).name) }}, span))",
                            eid.0, op.id.0
                        );
                    }
                    OpBody::Expr(expr) => {
                        if op.params.is_empty() && !op.is_recursive && op.level == OpLevel::Constant
                        {
                            let _ = writeln!(
                                this.out,
                                "    if let Some(cached) = ctx.cached_const_op_aval(OpId({})) {{ return Ok(cached); }}",
                                op.id.0
                            );
                        }

                        let proj = this.analysis.memo_proj[idx].as_ref();
                        let guard_prefix = |guard_ops: &[OpId]| -> String {
                            if guard_ops.is_empty() {
                                String::new()
                            } else {
                                let checks = guard_ops
                                    .iter()
                                    .map(|g| {
                                        format!("ctx.resolve_op(OpId({0})) == OpId({0})", g.0)
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" && ");
                                format!("{checks} && ")
                            }
                        };
                        if let Some(slot) = m0 {
                            let _ = writeln!(
                                this.out,
                                "    if sv.has_complete_cur() && ctx.can_memo_0(OpId({}), in_prime)",
                                op.id.0
                            );
                            let _ = writeln!(
                                this.out,
                                "        && let Some(c) = cache.as_deref_mut()"
                            );
                            let _ = writeln!(
                                this.out,
                                "        && let Some(hit) = c.get0({slot}) {{ return Ok(hit); }}"
                            );
                        } else if let Some(slot) = m1 {
                            let p0 = op.params[0].local.0;
                            if let Some(MemoProj::Param0OneField { field, guard_ops }) = proj {
                                let gpref = guard_prefix(guard_ops);
                                let _ = writeln!(
                                    this.out,
                                    "    let _memo_k0_opt = if {gpref}sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime) {{",
                                    op.id.0
                                );
                                let _ = writeln!(
                                    this.out,
                                    "        l_{p0}.try_field_fast(StrId({}), ctx.shapes())",
                                    field.0
                                );
                                let _ = writeln!(this.out, "    }} else {{");
                                let _ = writeln!(this.out, "        None");
                                let _ = writeln!(this.out, "    }};");
                                let _ = writeln!(this.out, "    if let Some(_mk0) = _memo_k0_opt");
                                let _ = writeln!(this.out, "        && let Some(ref c) = cache");
                                let _ = writeln!(
                                    this.out,
                                    "        && let Some(hit) = c.get1({slot}, _mk0, ctx.shapes()) {{ return Ok(hit); }}"
                                );
                            } else {
                                let _ = writeln!(this.out, "    let _memo_k0 = l_{p0};");
                                let _ = writeln!(
                                    this.out,
                                    "    if sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime)",
                                    op.id.0
                                );
                                let _ = writeln!(this.out, "        && let Some(ref c) = cache");
                                let _ = writeln!(
                                    this.out,
                                    "        && let Some(hit) = c.get1({slot}, _memo_k0, ctx.shapes()) {{ return Ok(hit); }}"
                                );
                            }
                        } else if let Some(slot) = m2 {
                            let p0 = op.params[0].local.0;
                            match proj {
                                Some(MemoProj::Param0TwoFields {
                                    field0,
                                    field1,
                                    guard_ops,
                                }) => {
                                    let gpref = guard_prefix(guard_ops);
                                    let _ = writeln!(
                                        this.out,
                                        "    let _memo_keys_opt = if {gpref}sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime) {{",
                                        op.id.0
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        l_{p0}.try_field_fast(StrId({}), ctx.shapes()).and_then(|_mf0| l_{p0}.try_field_fast(StrId({}), ctx.shapes()).map(|_mf1| (_mf0, _mf1)))",
                                        field0.0, field1.0
                                    );
                                    let _ = writeln!(this.out, "    }} else {{");
                                    let _ = writeln!(this.out, "        None");
                                    let _ = writeln!(this.out, "    }};");
                                    let _ = writeln!(
                                        this.out,
                                        "    if let Some((_mk0, _mk1)) = _memo_keys_opt"
                                    );
                                    let _ = writeln!(this.out, "        && let Some(ref c) = cache");
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(hit) = c.get2({slot}, _mk0, _mk1, ctx.shapes()) {{ return Ok(hit); }}"
                                    );
                                }
                                Some(MemoProj::Param0OneFieldWithParam1 { field, guard_ops }) => {
                                    let p1 = op.params[1].local.0;
                                    let gpref = guard_prefix(guard_ops);
                                    let _ = writeln!(this.out, "    let _memo_p1 = l_{p1};");
                                    let _ = writeln!(
                                        this.out,
                                        "    let _memo_k0_opt = if {gpref}sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime) {{",
                                        op.id.0
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        l_{p0}.try_field_fast(StrId({}), ctx.shapes())",
                                        field.0
                                    );
                                    let _ = writeln!(this.out, "    }} else {{");
                                    let _ = writeln!(this.out, "        None");
                                    let _ = writeln!(this.out, "    }};");
                                    let _ = writeln!(
                                        this.out,
                                        "    if let Some(_mk0) = _memo_k0_opt"
                                    );
                                    let _ = writeln!(this.out, "        && let Some(ref c) = cache");
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(hit) = c.get2({slot}, _mk0, _memo_p1, ctx.shapes()) {{ return Ok(hit); }}"
                                    );
                                }
                                _ => {
                                    let p1 = op.params[1].local.0;
                                    let _ = writeln!(this.out, "    let _memo_k0 = l_{p0};");
                                    let _ = writeln!(this.out, "    let _memo_k1 = l_{p1};");
                                    let _ = writeln!(
                                        this.out,
                                        "    if sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime)",
                                        op.id.0
                                    );
                                    let _ = writeln!(this.out, "        && let Some(ref c) = cache");
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(hit) = c.get2({slot}, _memo_k0, _memo_k1, ctx.shapes()) {{ return Ok(hit); }}"
                                    );
                                }
                            }
                        }

                        let res_var = if masked_items.is_some() {
                            let masked_fname = Self::fn_name_op_masked(op);
                            let _ = writeln!(
                                this.out,
                                "    let _masked_res = {masked_fname}(eval, ctx, bump, cache.as_deref_mut(), sv, in_prime, u64::MAX, span, depth)?;"
                            );
                            "_masked_res".to_owned()
                        } else {
                            let mut env = LocalEnv::new();
                            for p in &op.params {
                                let pname = format!("l_{}", p.local.0);
                                if first_order {
                                    env.bind_aval(p.local, pname);
                                } else {
                                    env.bind_fastval(p.local, pname);
                                }
                            }
                            for &(hptr, hslot) in &this.analysis.param_indep_hoists[idx] {
                                env.memo0_hoists.insert(hptr, (hslot, op.id));
                            }

                            if let Some(kind) = &this.analysis.rec_loop[idx] {
                                this.emit_rec_loop_body(op, kind, expr, &mut env)
                            } else {
                                this.emit_aval_expr(
                                    expr,
                                    &mut env,
                                    EvalMode::Pure {
                                        sv: "sv",
                                        in_prime: "in_prime",
                                    },
                                    "cache.as_deref_mut()",
                                    "depth",
                                    "    ",
                                )
                            }
                        };

                        if let Some(slot) = m0 {
                            let _ = writeln!(
                                this.out,
                                "    if sv.has_complete_cur() && ctx.can_memo_0(OpId({}), in_prime)",
                                op.id.0
                            );
                            let _ = writeln!(this.out, "        && let Some(ref mut c) = cache {{");
                            let _ = writeln!(this.out, "        c.put0({slot}, {res_var});");
                            let _ = writeln!(this.out, "    }}");
                        } else if let Some(slot) = m1 {
                            if matches!(proj, Some(MemoProj::Param0OneField { .. })) {
                                let _ = writeln!(this.out, "    if let Some(_mk0) = _memo_k0_opt");
                                let _ =
                                    writeln!(this.out, "        && let Some(ref mut c) = cache {{");
                                let _ =
                                    writeln!(this.out, "        c.put1({slot}, _mk0, {res_var});");
                                let _ = writeln!(this.out, "    }}");
                            } else {
                                let _ = writeln!(
                                    this.out,
                                    "    if sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime)",
                                    op.id.0
                                );
                                let _ =
                                    writeln!(this.out, "        && let Some(ref mut c) = cache {{");
                                let _ = writeln!(
                                    this.out,
                                    "        c.put1({slot}, _memo_k0, {res_var});"
                                );
                                let _ = writeln!(this.out, "    }}");
                            }
                        } else if let Some(slot) = m2 {
                            match proj {
                                Some(MemoProj::Param0TwoFields { .. }) => {
                                    let _ = writeln!(
                                        this.out,
                                        "    if let Some((_mk0, _mk1)) = _memo_keys_opt"
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(ref mut c) = cache {{"
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        c.put2({slot}, _mk0, _mk1, {res_var});"
                                    );
                                    let _ = writeln!(this.out, "    }}");
                                }
                                Some(MemoProj::Param0OneFieldWithParam1 { .. }) => {
                                    let _ = writeln!(
                                        this.out,
                                        "    if let Some(_mk0) = _memo_k0_opt"
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(ref mut c) = cache {{"
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        c.put2({slot}, _mk0, _memo_p1, {res_var});"
                                    );
                                    let _ = writeln!(this.out, "    }}");
                                }
                                _ => {
                                    let _ = writeln!(
                                        this.out,
                                        "    if sv.has_complete_cur() && ctx.can_memo_arg(OpId({}), in_prime)",
                                        op.id.0
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        && let Some(ref mut c) = cache {{"
                                    );
                                    let _ = writeln!(
                                        this.out,
                                        "        c.put2({slot}, _memo_k0, _memo_k1, {res_var});"
                                    );
                                    let _ = writeln!(this.out, "    }}");
                                }
                            }
                        }

                        let _ = writeln!(this.out, "    Ok({res_var})");
                    }
                }
                let _ = writeln!(this.out, "}}\n");
            });
        }
    }

    // -----------------------------------------------------------------------
    // Recursive tail & accumulative loop emission (`RecLoopKind`)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_lines)]
    fn emit_rec_loop_body(
        &mut self,
        op: &OpDef,
        kind: &RecLoopKind<'a>,
        full_expr: &'a HirExpr,
        env: &mut LocalEnv,
    ) -> String {
        let out_var = self.fresh_tmp("_rec_res");
        let lbl = self.fresh_lbl("rec_loop");
        let indent = "    ";
        let _ = writeln!(self.out, "{indent}let mut _rec_steps: usize = 0;");
        match kind {
            RecLoopKind::Tail => {
                let _ = writeln!(
                    self.out,
                    "{indent}let {out_var}: eistla_ir::AVal<'a> = {lbl}: loop {{"
                );
                self.emit_tail_stmt(op, full_expr, env, &lbl, "        ");
                let _ = writeln!(self.out, "{indent}}};");
            }
            RecLoopKind::UnionAccum {
                cond,
                base,
                step,
                call_args,
            } => {
                let _ = writeln!(
                    self.out,
                    "{indent}let mut _acc = eistla_ir::BumpVec::new(bump);"
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let mut _tail_inf: Option<eistla_ir::AVal<'a>> = None;"
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let mut _bad_lhs: Option<eistla_ir::AVal<'a>> = None;"
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let {out_var}: eistla_ir::AVal<'a> = {lbl}: loop {{"
                );
                let c_var = self.emit_bool_expr(
                    cond,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "(depth + _rec_steps)",
                    "        ",
                );
                let _ = writeln!(self.out, "        if {c_var} {{");
                let b_var = self.emit_aval_expr(
                    base,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "(depth + _rec_steps)",
                    "            ",
                );
                let _ = writeln!(
                    self.out,
                    r"            if let Some(_b) = _bad_lhs {{ _b.ensure_is_set(span)?; }}
            if _rec_steps == 0 {{ break {lbl} {b_var}; }}
            if _acc.is_empty() && _tail_inf.is_none() {{
                {b_var}.ensure_is_set(span)?;
                break {lbl} {b_var};
            }}
            if {b_var}.is_finite() {{
                {b_var}.for_each_elem(ctx.shapes(), bump, span, |_e| {{
                    _acc.push(_e);
                    Ok(true)
                }})?;
            }} else {{
                {b_var}.ensure_is_set(span)?;
                _tail_inf = Some(match _tail_inf {{
                    Some(_prev) => _prev.union({b_var}, ctx.shapes(), bump, span)?,
                    None => {b_var},
                }});
            }}
            let _fin = if _acc.is_empty() {{
                _tail_inf.unwrap_or_else(eistla_ir::AVal::empty_set)
            }} else {{
                let _s = eistla_ir::AVal::normalize_set_vec(_acc, ctx.shapes(), span)?;
                match _tail_inf {{
                    Some(_prev) => _s.union(_prev, ctx.shapes(), bump, span)?,
                    None => _s,
                }}
            }};
            break {lbl} _fin;
        }}"
                );
                let st_var = self.emit_aval_expr(
                    step,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "(depth + _rec_steps)",
                    "        ",
                );
                let _ = writeln!(
                    self.out,
                    r"        if {st_var}.is_finite() {{
            {st_var}.for_each_elem(ctx.shapes(), bump, span, |_e| {{
                _acc.push(_e);
                Ok(true)
            }})?;
        }} else if {st_var}.is_set() {{
            _tail_inf = Some(match _tail_inf {{
                Some(_prev) => _prev.union({st_var}, ctx.shapes(), bump, span)?,
                None => {st_var},
            }});
        }} else if _bad_lhs.is_none() {{
            _bad_lhs = Some({st_var});
        }}"
                );
                self.emit_tail_param_rebind(op, call_args, env, "(depth + _rec_steps)", "        ");
                let _ = writeln!(
                    self.out,
                    r"        _rec_steps += 1;
        if depth + _rec_steps > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}
        continue {lbl};
{indent}}};"
                );
            }
            RecLoopKind::SeqConcatAccum {
                prefix,
                cond,
                base,
                call_args,
                always_eval_prefix,
            } => {
                let _ = writeln!(
                    self.out,
                    "{indent}let mut _acc = eistla_ir::BumpVec::new(bump);"
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let mut _bad_lhs: Option<eistla_ir::AVal<'a>> = None;"
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let {out_var}: eistla_ir::AVal<'a> = {lbl}: loop {{"
                );
                if *always_eval_prefix {
                    let pf_var = self.emit_aval_expr(
                        prefix,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "        ",
                    );
                    let _ = writeln!(
                        self.out,
                        "        if {pf_var}.is_seq() {{ for &_e in {pf_var}.as_seq(span)? {{ _acc.push(_e); }} }} else if _bad_lhs.is_none() {{ _bad_lhs = Some({pf_var}); }}"
                    );
                    let c_var = self.emit_bool_expr(
                        cond,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "        ",
                    );
                    let _ = writeln!(self.out, "        if {c_var} {{");
                    let b_var = self.emit_aval_expr(
                        base,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "            ",
                    );
                    let _ = writeln!(
                        self.out,
                        r"            if let Some(_b) = _bad_lhs {{ let _ = _b.as_seq(span)?; }}
            let _bs = {b_var}.as_seq(span)?;
            if _acc.is_empty() {{ break {lbl} {b_var}; }}
            for &_e in _bs {{ _acc.push(_e); }}
            break {lbl} eistla_ir::AVal::from_seq_vec(_acc);
        }}"
                    );
                } else {
                    let c_var = self.emit_bool_expr(
                        cond,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "        ",
                    );
                    let _ = writeln!(self.out, "        if {c_var} {{");
                    let b_var = self.emit_aval_expr(
                        base,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "            ",
                    );
                    let _ = writeln!(
                        self.out,
                        r"            if _rec_steps == 0 {{ break {lbl} {b_var}; }}
            if let Some(_b) = _bad_lhs {{ let _ = _b.as_seq(span)?; }}
            let _bs = {b_var}.as_seq(span)?;
            if _acc.is_empty() {{ break {lbl} {b_var}; }}
            for &_e in _bs {{ _acc.push(_e); }}
            break {lbl} eistla_ir::AVal::from_seq_vec(_acc);
        }}"
                    );
                    let pf_var = self.emit_aval_expr(
                        prefix,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        "        ",
                    );
                    let _ = writeln!(
                        self.out,
                        "        if {pf_var}.is_seq() {{ for &_e in {pf_var}.as_seq(span)? {{ _acc.push(_e); }} }} else if _bad_lhs.is_none() {{ _bad_lhs = Some({pf_var}); }}"
                    );
                }
                self.emit_tail_param_rebind(op, call_args, env, "(depth + _rec_steps)", "        ");
                let _ = writeln!(self.out, "        _rec_steps += 1;");
                let _ = writeln!(
                    self.out,
                    "        if depth + _rec_steps > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                );
                let _ = writeln!(self.out, "        continue {lbl};");
                let _ = writeln!(self.out, "{indent}}};");
            }
        }
        out_var
    }

    fn emit_tail_param_rebind(
        &mut self,
        op: &OpDef,
        args: &'a [HirExpr],
        env: &mut LocalEnv,
        depth_expr: &str,
        indent: &str,
    ) {
        let mut new_vals = Vec::with_capacity(args.len());
        for a in args {
            let v = self.emit_aval_expr(
                a,
                env,
                EvalMode::Pure {
                    sv: "sv",
                    in_prime: "in_prime",
                },
                "cache.as_deref_mut()",
                depth_expr,
                indent,
            );
            new_vals.push(v);
        }
        for (p, nv) in op.params.iter().zip(new_vals) {
            let _ = writeln!(self.out, "{indent}l_{} = {nv};", p.local.0);
        }
    }

    fn emit_tail_stmt(
        &mut self,
        op: &OpDef,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        lbl: &str,
        indent: &str,
    ) {
        match expr {
            HirExpr::OpCall {
                op: callee, args, ..
            } if *callee == op.id => {
                self.emit_tail_param_rebind(op, args, env, "(depth + _rec_steps)", indent);
                let _ = writeln!(self.out, "{indent}_rec_steps += 1;");
                let _ = writeln!(
                    self.out,
                    "{indent}if depth + _rec_steps > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                );
                let _ = writeln!(self.out, "{indent}continue {lbl};");
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let c = self.emit_bool_expr(
                    cond,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "(depth + _rec_steps)",
                    indent,
                );
                let _ = writeln!(self.out, "{indent}if {c} {{");
                self.emit_tail_stmt(op, then_br, env, lbl, &format!("{indent}    "));
                let _ = writeln!(self.out, "{indent}}} else {{");
                self.emit_tail_stmt(op, else_br, env, lbl, &format!("{indent}    "));
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::Case { arms, other, span } => {
                for (c, b) in arms {
                    let cv = self.emit_bool_expr(
                        c,
                        env,
                        EvalMode::Pure {
                            sv: "sv",
                            in_prime: "in_prime",
                        },
                        "cache.as_deref_mut()",
                        "(depth + _rec_steps)",
                        indent,
                    );
                    let _ = writeln!(self.out, "{indent}if {cv} {{");
                    self.emit_tail_stmt(op, b, env, lbl, &format!("{indent}    "));
                    let _ = writeln!(self.out, "{indent}}}");
                }
                if let Some(o) = other {
                    self.emit_tail_stmt(op, o, env, lbl, indent);
                } else {
                    let _ = writeln!(
                        self.out,
                        "{indent}return Err(fast_overflow_err({}, \"CASE expression had no matching arm and no OTHER\"));",
                        span_expr(*span)
                    );
                }
            }
            HirExpr::Let { defs, body, .. } => {
                let saved_env = env.clone();
                self.setup_let_defs(
                    defs,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    indent,
                );
                self.emit_tail_stmt(op, body, env, lbl, indent);
                *env = saved_env;
            }
            _ => {
                let v = self.emit_aval_expr(
                    expr,
                    env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "(depth + _rec_steps)",
                    indent,
                );
                let _ = writeln!(self.out, "{indent}break {lbl} {v};");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pure AVal / bool / i64 Expression Emitters
    // -----------------------------------------------------------------------

    fn mode_sv_inprime(mode: EvalMode) -> (&'static str, &'static str) {
        match mode {
            EvalMode::Pure { sv, in_prime } => (sv, in_prime),
            EvalMode::Action { in_prime } => {
                ("&solver.sv()", if in_prime { "true" } else { "false" })
            }
        }
    }

    fn emit_split_sv_cache(
        &mut self,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> (String, &'static str, String, String) {
        match mode {
            EvalMode::Pure { sv, in_prime } => (
                sv.to_owned(),
                in_prime,
                cache_expr.to_owned(),
                depth_expr.to_owned(),
            ),
            EvalMode::Action { in_prime } => {
                let d_var = self.fresh_tmp("_sd");
                let sv_var = self.fresh_tmp("_ssv");
                let ca_var = self.fresh_tmp("_sca");
                let _ = writeln!(self.out, "{indent}let {d_var} = {depth_expr};");
                let _ = writeln!(
                    self.out,
                    "{indent}let ({sv_var}, {ca_var}) = solver.split_sv_cache();"
                );
                let ip = if in_prime { "true" } else { "false" };
                (format!("&{sv_var}"), ip, ca_var, d_var)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_aval_expr(
        &mut self,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let ptr = std::ptr::from_ref::<HirExpr>(expr) as usize;
        if let Some((cell, guard_ops)) = env.hoists.get(&ptr).cloned() {
            let out = self.fresh_tmp("_h");
            let mut inner_env = env.clone();
            inner_env.hoists.remove(&ptr);
            let (_, ip_expr) = Self::mode_sv_inprime(mode);
            let guard = if guard_ops.is_empty() {
                String::new()
            } else {
                let conds: Vec<String> = guard_ops
                    .iter()
                    .map(|g| format!("ctx.can_memo_arg(OpId({}), {ip_expr})", g.0))
                    .collect();
                format!("{} && ", conds.join(" && "))
            };
            let _ = writeln!(
                self.out,
                "{indent}let {out} = if {guard}let Some(_hv) = {cell} {{ _hv }} else {{"
            );
            let computed = self.emit_aval_expr(
                expr,
                &mut inner_env,
                mode,
                cache_expr,
                depth_expr,
                &format!("{indent}    "),
            );
            if guard.is_empty() {
                let _ = writeln!(self.out, "{indent}    {cell} = Some({computed});");
            } else {
                let raw_guard = &guard[..guard.len() - 4];
                let _ = writeln!(
                    self.out,
                    "{indent}    if {raw_guard} {{ {cell} = Some({computed}); }}"
                );
            }
            let _ = writeln!(self.out, "{indent}    {computed}");
            let _ = writeln!(self.out, "{indent}}};");
            return out;
        }
        if let EvalMode::Pure { sv, in_prime } = mode
            && let Some(&(hslot, enc_op)) = env.memo0_hoists.get(&ptr)
        {
            let out = self.fresh_tmp("_mh0");
            let mut inner_env = env.clone();
            inner_env.memo0_hoists.remove(&ptr);
            let _ = writeln!(
                self.out,
                "{indent}let {out} = if {sv}.has_complete_cur() && ctx.can_memo_arg(OpId({}), {in_prime}) && let Some(ref mut c) = {cache_expr} && let Some(hit) = c.get0({hslot}) {{",
                enc_op.0
            );
            let _ = writeln!(self.out, "{indent}    hit");
            let _ = writeln!(self.out, "{indent}}} else {{");
            let inner_i = format!("{indent}    ");
            let computed =
                self.emit_aval_expr(expr, &mut inner_env, mode, cache_expr, depth_expr, &inner_i);
            let _ = writeln!(
                self.out,
                "{inner_i}if {sv}.has_complete_cur() && ctx.can_memo_arg(OpId({}), {in_prime}) && let Some(ref mut c) = {cache_expr} {{",
                enc_op.0
            );
            let _ = writeln!(self.out, "{inner_i}    c.put0({hslot}, {computed});");
            let _ = writeln!(self.out, "{inner_i}}}");
            let _ = writeln!(self.out, "{inner_i}{computed}");
            let _ = writeln!(self.out, "{indent}}};");
            return out;
        }

        let (sv_expr, ip_expr) = Self::mode_sv_inprime(mode);

        match expr {
            HirExpr::Bool(b) => format!("eistla_ir::AVal::bool_val({b})"),
            HirExpr::Int(n) => format!("eistla_ir::AVal::int({})", i64_lit_expr(*n)),
            HirExpr::Str(s) => format!("eistla_ir::AVal::str_id(StrId({}))", s.0),
            HirExpr::BuiltinSet(bs) => {
                format!("eistla_ir::AVal::make_builtin_set(BuiltinSet::{bs:?}, bump)")
            }
            HirExpr::StateVar { var, span } => {
                let t = self.fresh_tmp("_sv");
                let idx = usize::from(var.0);
                let sp = span_expr(*span);
                match mode {
                    EvalMode::Action { in_prime } if self.spec.vars.len() <= 128 => {
                        let bit = 1u128 << idx;
                        if in_prime {
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = if !solver.is_init && (solver.bound_mask & {bit}u128) != 0 {{ solver.partial[{idx}] }} else {{ return Err(fast_unbound_var_err(&eval.spec, {idx}, {sp})); }};"
                            );
                        } else {
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = if !solver.is_init {{ solver.unprimed[{idx}] }} else if (solver.bound_mask & {bit}u128) != 0 {{ solver.partial[{idx}] }} else {{ return Err(fast_unbound_var_err(&eval.spec, {idx}, {sp})); }};"
                            );
                        }
                    }
                    EvalMode::Pure {
                        sv,
                        in_prime: "false",
                    } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = {sv}.get_var_cur(&eval.spec, {idx}, {sp})?;"
                        );
                    }
                    EvalMode::Pure {
                        sv,
                        in_prime: "true",
                    } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = {sv}.get_var_next(&eval.spec, {idx}, {sp})?;"
                        );
                    }
                    _ => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = {sv_expr}.get_var(&eval.spec, VarId({}), {ip_expr}, {sp})?;",
                            var.0
                        );
                    }
                }
                t
            }
            HirExpr::LocalVar { local, span } => {
                self.emit_read_local(*local, *span, env, mode, cache_expr, depth_expr, indent)
            }
            HirExpr::Const { cid, op, span } => {
                let t = self.fresh_tmp("_c");
                let sp = span_expr(*span);
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = if let Some(_cv) = ctx.fast_const_op(OpId({})) {{ _cv }} else {{",
                    op.0
                );
                let _ = writeln!(
                    self.out,
                    "{indent}    let _res = ctx.resolve_op(OpId({}));",
                    op.0
                );
                let _ = writeln!(self.out, "{indent}    if _res != OpId({}) {{", op.0);
                let (cs, cip, cce, cd) = self.emit_split_sv_cache(
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}        "),
                );
                let _ = writeln!(
                    self.out,
                    "{indent}        eval.dispatch_op_fast(ctx, bump, {cce}, _res, {cs}, {cip}, &[], {sp}, {cd} + 1)?"
                );
                let _ = writeln!(self.out, "{indent}    }} else {{");
                let _ = writeln!(
                    self.out,
                    "{indent}        ctx.const_aval(ConstId({}))",
                    cid.0
                );
                let _ = writeln!(
                    self.out,
                    "{indent}            .ok_or_else(|| EvalError::new(EvalErrorKind::ConfigError {{ message: format!(\"Constant `{{}}` is not assigned a value\", eval.spec.op(OpId({})).name) }}, {sp}))?",
                    op.0
                );
                let _ = writeln!(self.out, "{indent}    }}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::OpCall { op, args, span } => {
                self.emit_op_call_aval(*op, args, *span, env, mode, cache_expr, depth_expr, indent)
            }
            HirExpr::LocalCall { local, args, span } => self.emit_local_call_aval(
                *local, args, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::OpRef { span, .. } | HirExpr::Lambda { span, .. } => {
                let t = self.fresh_tmp("_err");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_type_err({}, \"Operator reference or LAMBDA cannot be evaluated as a plain value\"));",
                    span_expr(*span)
                );
                t
            }
            HirExpr::Not(_, _)
            | HirExpr::And(_, _)
            | HirExpr::Or(_, _)
            | HirExpr::Implies(_, _, _)
            | HirExpr::Iff(_, _, _)
            | HirExpr::Forall { .. }
            | HirExpr::Exists { .. } => {
                let b = self.emit_bool_expr(expr, env, mode, cache_expr, depth_expr, indent);
                format!("eistla_ir::AVal::bool_val({b})")
            }
            HirExpr::UnaryOp {
                op: UnaryOp::Neg, ..
            } => {
                let n = self.emit_int_expr(expr, env, mode, cache_expr, depth_expr, indent);
                format!("eistla_ir::AVal::int({n})")
            }
            HirExpr::BinOp { op, lhs, rhs, span } => self.emit_binop_aval(
                *op, lhs, rhs, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                if let Some((positive, k_lid, k_expr, f_expr, f_span)) =
                    match_in_domain_local_cond(cond)
                    && let Some(scope) = eval_mode_prime_scope(mode)
                    && let Some(fkey) = self.extract_func_key(f_expr)
                    && !env.func_entry_vals.contains_key(&(fkey, scope, k_lid))
                {
                    let k_v =
                        self.emit_aval_expr(k_expr, env, mode, cache_expr, depth_expr, indent);
                    let f_v =
                        self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
                    let fv = self.fresh_tmp("_fv");
                    let t = self.fresh_tmp("_if");
                    let fsp = span_expr(f_span);
                    let saved = env.clone();
                    let inner_indent = format!("{indent}    ");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if let Some({fv}) = {f_v}.get_opt({k_v}, ctx.shapes(), {fsp})? {{"
                    );
                    if positive {
                        env.bind_func_entry_val(fkey, scope, k_lid, fv);
                        let tv = self.emit_aval_expr(
                            then_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{tv}");
                        *env = saved;
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let ev = self.emit_aval_expr(
                            else_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{ev}");
                    } else {
                        env.bind_func_entry_val(fkey, scope, k_lid, fv);
                        let ev = self.emit_aval_expr(
                            else_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{ev}");
                        *env = saved;
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let tv = self.emit_aval_expr(
                            then_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{tv}");
                    }
                    let _ = writeln!(self.out, "{indent}}};");
                    return t;
                }
                let c = self.emit_bool_expr(cond, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_if");
                let _ = writeln!(self.out, "{indent}let {t} = if {c} {{");
                let tv = self.emit_aval_expr(
                    then_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {tv}");
                let _ = writeln!(self.out, "{indent}}} else {{");
                let ev = self.emit_aval_expr(
                    else_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {ev}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Case { arms, other, span } => {
                let t = self.fresh_tmp("_case");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = 'case_{t}: {{"
                );
                for (c, b) in arms {
                    let cv = self.emit_bool_expr(
                        c,
                        env,
                        mode,
                        cache_expr,
                        depth_expr,
                        &format!("{indent}    "),
                    );
                    let _ = writeln!(self.out, "{indent}    if {cv} {{");
                    let bv = self.emit_aval_expr(
                        b,
                        env,
                        mode,
                        cache_expr,
                        depth_expr,
                        &format!("{indent}        "),
                    );
                    let _ = writeln!(self.out, "{indent}        break 'case_{t} {bv};");
                    let _ = writeln!(self.out, "{indent}    }}");
                }
                if let Some(o) = other {
                    let ov = self.emit_aval_expr(
                        o,
                        env,
                        mode,
                        cache_expr,
                        depth_expr,
                        &format!("{indent}    "),
                    );
                    let _ = writeln!(self.out, "{indent}    {ov}");
                } else {
                    let _ = writeln!(
                        self.out,
                        "{indent}    return Err(fast_overflow_err({}, \"CASE expression had no matching arm and no OTHER\"));",
                        span_expr(*span)
                    );
                }
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Let { defs, body, .. } => {
                let t = self.fresh_tmp("_let");
                let _ = writeln!(self.out, "{indent}let {t} = {{");
                let saved = env.clone();
                let inner_indent = format!("{indent}    ");
                self.setup_let_defs(defs, env, mode, &inner_indent);
                let bv =
                    self.emit_aval_expr(body, env, mode, cache_expr, depth_expr, &inner_indent);
                *env = saved;
                let _ = writeln!(self.out, "{inner_indent}{bv}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Choose { binder, body, span } => self.emit_choose_expr(
                binder, body, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::SetEnum(items, span) => self.emit_set_enum(
                expr, items, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::SetFilter { binder, pred, span } => self.emit_set_filter(
                binder, pred, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::SetMap {
                expr: map_e,
                binders,
                span,
            } => self.emit_set_map(
                map_e, binders, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::FuncCtor {
                binders,
                body,
                span,
            } => self.emit_func_ctor(
                expr, binders, body, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::FuncSet {
                domain,
                codomain,
                span,
            } => {
                let d = self.emit_aval_expr(domain, env, mode, cache_expr, depth_expr, indent);
                let c = self.emit_aval_expr(codomain, env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(*span);
                let t = self.fresh_tmp("_fs");
                let _ = writeln!(self.out, "{indent}{d}.ensure_is_set({sp})?;");
                let _ = writeln!(self.out, "{indent}{c}.ensure_is_set({sp})?;");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_func_set({d}, {c}, ctx.shapes(), bump);"
                );
                t
            }
            HirExpr::FuncApp { func, args, span } => {
                if args.len() == 1
                    && let HirExpr::LocalVar { local, .. } = &args[0]
                    && let Some(scope) = eval_mode_prime_scope(mode)
                    && let Some(fkey) = self.extract_func_key(func)
                    && let Some(val_ident) =
                        env.func_entry_vals.get(&(fkey, scope, *local)).cloned()
                {
                    if let PureFuncKey::PureOp1Local(op_id, _) = fkey {
                        let t = self.fresh_tmp("_fop");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = if ctx.resolve_op(OpId({0})) == OpId({0}) && ctx.can_memo_arg(OpId({0}), false) {{",
                            op_id.0
                        );
                        let _ = writeln!(self.out, "{indent}    {val_ident}");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let inner_indent = format!("{indent}    ");
                        let f = self.emit_aval_expr(
                            func,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let k = self.emit_aval_expr(
                            &args[0],
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(
                            self.out,
                            "{inner_indent}{f}.apply_fast({k}, ctx.shapes(), {})?",
                            span_expr(*span)
                        );
                        let _ = writeln!(self.out, "{indent}}};");
                        return t;
                    }
                    return val_ident;
                }
                let f = self.emit_aval_expr(func, env, mode, cache_expr, depth_expr, indent);
                if args.len() == 1 && crate::opt::is_guaranteed_int_expr(&args[0]) {
                    let ki =
                        self.emit_int_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_fa");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {f}.apply_int_fast({ki}, ctx.shapes(), {})?;",
                        span_expr(*span)
                    );
                    return t;
                }
                let k = if args.len() == 1 {
                    self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent)
                } else {
                    let mut elems = Vec::with_capacity(args.len());
                    for a in args {
                        elems.push(
                            self.emit_aval_expr(a, env, mode, cache_expr, depth_expr, indent),
                        );
                    }
                    let seq_tmp = self.fresh_tmp("_fk");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {seq_tmp} = eistla_ir::AVal::make_seq(&[{}], bump);",
                        elems.join(", ")
                    );
                    seq_tmp
                };
                let t = self.fresh_tmp("_fa");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {f}.apply_fast({k}, ctx.shapes(), {})?;",
                    span_expr(*span)
                );
                t
            }
            HirExpr::Domain(inner, span) => {
                let v = self.emit_aval_expr(inner, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_dom");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {v}.domain(ctx.shapes(), bump, {})?;",
                    span_expr(*span)
                );
                t
            }
            HirExpr::Subset(inner, span) => {
                let v = self.emit_aval_expr(inner, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_sub");
                let _ = writeln!(
                    self.out,
                    "{indent}{v}.ensure_is_set({})?;",
                    span_expr(*span)
                );
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_subset({v}, bump);"
                );
                t
            }
            HirExpr::BigUnion(inner, span) => {
                let sp = span_expr(*span);
                if let HirExpr::SetMap {
                    expr: map_e,
                    binders,
                    ..
                } = inner.as_ref()
                {
                    let saved = env.clone();
                    self.prepare_licm_hoists(map_e, binders, env, indent);
                    let parts = self.fresh_tmp("_bup");
                    let t = self.fresh_tmp("_bu");
                    let _ = writeln!(
                        self.out,
                        "{indent}let mut {parts} = eistla_ir::BumpVec::new(bump);"
                    );
                    self.emit_set_map_nest(
                        binders, 0, map_e, &parts, env, mode, cache_expr, depth_expr, indent,
                    );
                    *env = saved;
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = eistla_ir::AVal::big_union_slices({parts}.into_slice(), ctx.shapes(), bump, {sp})?;"
                    );
                    return t;
                }
                let v = self.emit_aval_expr(inner, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_bu");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {v}.big_union(ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            HirExpr::Cross(sets, span) => {
                let mut vs = Vec::with_capacity(sets.len());
                for s in sets {
                    vs.push(self.emit_aval_expr(s, env, mode, cache_expr, depth_expr, indent));
                }
                let t = self.fresh_tmp("_cr");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_cross(&[{}], bump, {})?;",
                    vs.join(", "),
                    span_expr(*span)
                );
                t
            }
            HirExpr::Tuple(items, _) => {
                if items.is_empty() {
                    return "eistla_ir::AVal::empty_seq()".to_owned();
                }
                let mut vs = Vec::with_capacity(items.len());
                for it in items {
                    vs.push(self.emit_aval_expr(it, env, mode, cache_expr, depth_expr, indent));
                }
                let t = self.fresh_tmp("_tup");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_seq(&[{}], bump);",
                    vs.join(", ")
                );
                t
            }
            HirExpr::RecordCtor(fields, _) => {
                if fields.is_empty() {
                    return "eistla_ir::AVal::empty_seq()".to_owned();
                }
                let mut evaled: Vec<(StrId, String)> = Vec::with_capacity(fields.len());
                for (k, e) in fields {
                    let vv = self.emit_aval_expr(e, env, mode, cache_expr, depth_expr, indent);
                    evaled.push((*k, vv));
                }
                evaled.sort_unstable_by_key(|(k, _)| *k);
                evaled.dedup_by_key(|(k, _)| *k);
                let fids: Vec<StrId> = evaled.iter().map(|(k, _)| *k).collect();
                let t = self.fresh_tmp("_rec");
                if let Some(&sid) = self.analysis.shape_id_by_fields.get(&fids) {
                    let vals_str: Vec<&str> = evaled.iter().map(|(_, v)| v.as_str()).collect();
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = eistla_ir::AVal::make_record_with_shape(eistla_ir::aval::ShapeId({sid}), &[{}], bump);",
                        vals_str.join(", ")
                    );
                } else {
                    let pairs: Vec<String> = evaled
                        .iter()
                        .map(|(k, v)| format!("(StrId({}), {v})", k.0))
                        .collect();
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = eistla_ir::AVal::make_record_dynamic(&[{}], ctx.shapes(), bump);",
                        pairs.join(", ")
                    );
                }
                t
            }
            HirExpr::RecordSet(fields, span) => {
                if fields.is_empty() {
                    return "eistla_ir::AVal::make_record_set(&[], bump)".to_owned();
                }
                let sp = span_expr(*span);
                let mut evaled: Vec<(StrId, String)> = Vec::with_capacity(fields.len());
                for (k, e) in fields {
                    let vv = self.emit_aval_expr(e, env, mode, cache_expr, depth_expr, indent);
                    let _ = writeln!(self.out, "{indent}{vv}.ensure_is_set({sp})?;");
                    if !evaled.iter().any(|(ek, _)| ek == k) {
                        evaled.push((*k, vv));
                    }
                }
                let mut sorted_fids: Vec<StrId> = evaled.iter().map(|(k, _)| *k).collect();
                sorted_fids.sort_unstable();
                let pairs: Vec<String> = evaled
                    .iter()
                    .map(|(k, v)| format!("(StrId({}), {v})", k.0))
                    .collect();
                let t = self.fresh_tmp("_rs");
                if let Some(&sid) = self.analysis.shape_id_by_fields.get(&sorted_fids) {
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = eistla_ir::AVal::make_record_set_with_shape(eistla_ir::aval::ShapeId({sid}), &[{}], bump);",
                        pairs.join(", ")
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = eistla_ir::AVal::make_record_set(&[{}], bump);",
                        pairs.join(", ")
                    );
                }
                t
            }
            HirExpr::FieldAccess {
                record,
                field,
                span,
            } => {
                let rec = self.emit_aval_expr(record, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_fld");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {rec}.field_fast(StrId({}), ctx.shapes(), {})?;",
                    field.0,
                    span_expr(*span)
                );
                t
            }
            HirExpr::Except { base, updates, .. } => {
                let mut cur = self.emit_aval_expr(base, env, mode, cache_expr, depth_expr, indent);
                for u in updates {
                    let sp = span_expr(u.span);
                    let next_cur = self.fresh_tmp("_exc");
                    let old_var = self.fresh_tmp("_old");
                    if u.path.len() == 1 {
                        match &u.path[0] {
                            ExceptStep::Field(fid) => {
                                let _ = writeln!(
                                    self.out,
                                    "{indent}let {next_cur} = {cur}.except_single_field(StrId({}), |{old_var}| {{",
                                    fid.0
                                );
                                let saved = env.clone();
                                env.bind_aval(u.at_local, old_var);
                                let nv = self.emit_aval_expr(
                                    &u.value,
                                    env,
                                    mode,
                                    cache_expr,
                                    depth_expr,
                                    &format!("{indent}    "),
                                );
                                *env = saved;
                                let _ = writeln!(self.out, "{indent}    Ok({nv})");
                                let _ =
                                    writeln!(self.out, "{indent}}}, ctx.shapes(), bump, {sp})?;");
                            }
                            ExceptStep::Index(es) => {
                                let key_var = if es.len() == 1 {
                                    self.emit_aval_expr(
                                        &es[0], env, mode, cache_expr, depth_expr, indent,
                                    )
                                } else {
                                    let mut kv = Vec::with_capacity(es.len());
                                    for e in es {
                                        kv.push(self.emit_aval_expr(
                                            e, env, mode, cache_expr, depth_expr, indent,
                                        ));
                                    }
                                    let kt = self.fresh_tmp("_ek");
                                    let _ = writeln!(
                                        self.out,
                                        "{indent}let {kt} = eistla_ir::AVal::make_seq(&[{}], bump);",
                                        kv.join(", ")
                                    );
                                    kt
                                };
                                let _ = writeln!(
                                    self.out,
                                    "{indent}let {next_cur} = {cur}.except_single_index({key_var}, |{old_var}| {{"
                                );
                                let saved = env.clone();
                                env.bind_aval(u.at_local, old_var);
                                let nv = self.emit_aval_expr(
                                    &u.value,
                                    env,
                                    mode,
                                    cache_expr,
                                    depth_expr,
                                    &format!("{indent}    "),
                                );
                                *env = saved;
                                let _ = writeln!(self.out, "{indent}    Ok({nv})");
                                let _ =
                                    writeln!(self.out, "{indent}}}, ctx.shapes(), bump, {sp})?;");
                            }
                        }
                    } else {
                        let mut step_exprs = Vec::with_capacity(u.path.len());
                        for step in &u.path {
                            match step {
                                ExceptStep::Field(fid) => {
                                    step_exprs.push(format!(
                                        "eistla_ir::aval::ExceptStepVal::Field(StrId({}))",
                                        fid.0
                                    ));
                                }
                                ExceptStep::Index(es) => {
                                    let kv = if es.len() == 1 {
                                        self.emit_aval_expr(
                                            &es[0], env, mode, cache_expr, depth_expr, indent,
                                        )
                                    } else {
                                        let mut parts = Vec::with_capacity(es.len());
                                        for e in es {
                                            parts.push(self.emit_aval_expr(
                                                e, env, mode, cache_expr, depth_expr, indent,
                                            ));
                                        }
                                        let kt = self.fresh_tmp("_ek");
                                        let _ = writeln!(
                                            self.out,
                                            "{indent}let {kt} = eistla_ir::AVal::make_seq(&[{}], bump);",
                                            parts.join(", ")
                                        );
                                        kt
                                    };
                                    step_exprs
                                        .push(format!("eistla_ir::aval::ExceptStepVal::Key({kv})"));
                                }
                            }
                        }
                        let _ = writeln!(
                            self.out,
                            "{indent}let {next_cur} = {cur}.except_path(&[{}], |{old_var}| {{",
                            step_exprs.join(", ")
                        );
                        let saved = env.clone();
                        env.bind_aval(u.at_local, old_var);
                        let nv = self.emit_aval_expr(
                            &u.value,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &format!("{indent}    "),
                        );
                        *env = saved;
                        let _ = writeln!(self.out, "{indent}    Ok({nv})");
                        let _ = writeln!(self.out, "{indent}}}, ctx.shapes(), bump, {sp})?;");
                    }
                    cur = next_cur;
                }
                cur
            }
            HirExpr::Builtin { op, args, span } => {
                self.emit_builtin_aval(*op, args, *span, env, mode, cache_expr, depth_expr, indent)
            }
            HirExpr::Prime(inner, span) => {
                let t = self.fresh_tmp("_pr");
                let sp = span_expr(*span);
                let mut prime_env = env.clone();
                prime_env.hoists.clear();
                match mode {
                    EvalMode::Pure { sv, in_prime } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}if {in_prime} {{ return Err(fast_overflow_err({sp}, \"Nested prime (`''`) is invalid\")); }}"
                        );
                        let inner_v = self.emit_aval_expr(
                            inner,
                            &mut prime_env,
                            EvalMode::Pure {
                                sv,
                                in_prime: "true",
                            },
                            cache_expr,
                            depth_expr,
                            indent,
                        );
                        let _ = writeln!(self.out, "{indent}let {t} = {inner_v};");
                    }
                    EvalMode::Action { in_prime: true } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_overflow_err({sp}, \"Nested prime (`''`) is invalid\"));"
                        );
                    }
                    EvalMode::Action { in_prime: false } => {
                        let inner_v = self.emit_aval_expr(
                            inner,
                            &mut prime_env,
                            EvalMode::Action { in_prime: true },
                            cache_expr,
                            depth_expr,
                            indent,
                        );
                        let _ = writeln!(self.out, "{indent}let {t} = {inner_v};");
                    }
                }
                t
            }
            HirExpr::Unchanged(inner, span) => {
                let sp = span_expr(*span);
                match mode {
                    EvalMode::Action { in_prime: true }
                    | EvalMode::Pure {
                        in_prime: "true", ..
                    } => {
                        let t = self.fresh_tmp("_unch_err");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_overflow_err({sp}, \"Nested prime (`''`) is invalid\"));"
                        );
                        return t;
                    }
                    EvalMode::Pure { in_prime, .. } if in_prime != "false" => {
                        let _ = writeln!(
                            self.out,
                            "{indent}if {in_prime} {{ return Err(fast_overflow_err({sp}, \"Nested prime (`''`) is invalid\")); }}"
                        );
                    }
                    _ => {}
                }
                if let Some(psp) = find_static_nested_prime_in_env(inner, env) {
                    let t = self.fresh_tmp("_unch_err");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_overflow_err({}, \"Nested prime (`''`) is invalid\"));",
                        span_expr(psp)
                    );
                    return t;
                }
                let mut check_ops = Vec::new();
                collect_unchanged_0ary_ops_in_env(inner, env, &mut check_ops);
                if !check_ops.is_empty() {
                    let (_, _, _, d_expr) =
                        self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
                    for (oid, osp) in check_ops {
                        let _ = writeln!(
                            self.out,
                            "{indent}eval.check_unchanged_op_no_prime_dyn(ctx, OpId({}), {}, {d_expr})?;",
                            oid.0,
                            span_expr(osp)
                        );
                    }
                }
                let (mode_f, mode_t) = match mode {
                    EvalMode::Pure { sv, .. } => (
                        EvalMode::Pure {
                            sv,
                            in_prime: "false",
                        },
                        EvalMode::Pure {
                            sv,
                            in_prime: "true",
                        },
                    ),
                    EvalMode::Action { .. } => (
                        EvalMode::Action { in_prime: false },
                        EvalMode::Action { in_prime: true },
                    ),
                };
                let mut unch_env = env.clone();
                unch_env.hoists.clear();
                let l = self.emit_aval_expr(
                    inner,
                    &mut unch_env,
                    mode_f,
                    cache_expr,
                    depth_expr,
                    indent,
                );
                let r = self.emit_aval_expr(
                    inner,
                    &mut unch_env,
                    mode_t,
                    cache_expr,
                    depth_expr,
                    indent,
                );
                format!("eistla_ir::AVal::bool_val({l}.tla_eq({r}, ctx.shapes(), {sp})?)")
            }
            HirExpr::Enabled(inner, span) => {
                self.emit_enabled_aval(inner, *span, env, mode, cache_expr, depth_expr, indent)
            }
            HirExpr::Always(_, span)
            | HirExpr::Eventually(_, span)
            | HirExpr::LeadsTo(_, _, span)
            | HirExpr::BoxAction { span, .. }
            | HirExpr::WeakFairness { span, .. }
            | HirExpr::StrongFairness { span, .. } => {
                let t = self.fresh_tmp("_tmp_err");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_overflow_err({}, \"Temporal operator cannot be evaluated at state level\"));",
                    span_expr(*span)
                );
                t
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_read_local(
        &mut self,
        local: LocalId,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        match env.bindings.get(&local).cloned() {
            Some(LocalVarRepr::AValExpr(expr)) => expr,
            Some(LocalVarRepr::FastValExpr(expr)) => {
                let (sv_expr, ip_expr, ce, d_expr) =
                    self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_fv");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eval.resolve_fast_val(ctx, bump, {ce}, {expr}, {sv_expr}, {ip_expr}, {sp}, {d_expr})?;"
                );
                t
            }
            Some(LocalVarRepr::LazyHelper {
                cell,
                helper_fn,
                captured_args,
                memo_guard_in_pure,
                memo_guard_in_act,
                memo_flag,
                ..
            }) => {
                let emit_helper_call = |this: &mut Self,
                                        cell_expr: &str,
                                        call_indent: &str|
                 -> String {
                    let (sv_expr, ip_expr, ce, d_expr) =
                        this.emit_split_sv_cache(mode, cache_expr, depth_expr, call_indent);
                    let res = this.fresh_tmp("_lzc");
                    let _ = write!(
                        this.out,
                        "{call_indent}let {res} = {helper_fn}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, {cell_expr}, "
                    );
                    for (arg_expr, _) in &captured_args {
                        let _ = write!(this.out, "{arg_expr}, ");
                    }
                    let _ = writeln!(this.out, "{sp}, {d_expr})?;");
                    res
                };
                let cond = Self::memo_cond_for_mode(
                    mode,
                    &memo_guard_in_pure,
                    &memo_guard_in_act,
                    memo_flag.as_deref(),
                );
                if cond == "false" {
                    emit_helper_call(self, "None", indent)
                } else if cond == "true" {
                    let t = self.fresh_tmp("_lz");
                    let cell_arg = format!("Some({cell})");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if let Some(_v) = {cell}.get() {{ _v }} else {{"
                    );
                    let inner_i = format!("{indent}    ");
                    let hv = emit_helper_call(self, &cell_arg, &inner_i);
                    let _ = writeln!(self.out, "{inner_i}{hv}");
                    let _ = writeln!(self.out, "{indent}}};");
                    t
                } else {
                    let mc = self.fresh_tmp("_mc");
                    let t = self.fresh_tmp("_lz");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {mc} = if {cond} {{ Some({cell}) }} else {{ None }};"
                    );
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if let Some(_v) = {mc}.and_then(std::cell::Cell::get) {{ _v }} else {{"
                    );
                    let inner_i = format!("{indent}    ");
                    let hv = emit_helper_call(self, &mc, &inner_i);
                    let _ = writeln!(self.out, "{inner_i}{hv}");
                    let _ = writeln!(self.out, "{indent}}};");
                    t
                }
            }
            None => {
                let t = self.fresh_tmp("_miss");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_overflow_err({sp}, \"Unbound local variable {local:?}\"));"
                );
                t
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn setup_let_defs(
        &mut self,
        defs: &'a [LocalOpDef],
        env: &mut LocalEnv,
        mode: EvalMode,
        indent: &str,
    ) {
        let sname = self.struct_name;
        let mut bound_siblings: HashSet<LocalId> = HashSet::new();
        for d in defs {
            if d.params.is_empty() {
                let ptr = std::ptr::from_ref::<LocalOpDef>(d) as usize;
                let thunk_cid = self.closure_by_ptr.get(&ptr).copied().unwrap_or(0);
                let cell = self.fresh_tmp(&format!("_let_{}", d.local.0));
                let helper_id = self.let_helper_seq;
                self.let_helper_seq += 1;
                let helper_bucket = Self::cgu_bucket(helper_id);
                let helper_fn_name = format!("fast_let_helper_{helper_id}");
                let helper_fn = format!("cgu_{helper_bucket}::{helper_fn_name}");

                let (mut has_prime, overridable_ops) =
                    self.analyze_let_memo_safety(&d.body, Some(env));
                let is_pure_total = !expr_can_fail_or_side_fx(&d.body, None)
                    && !expr_calls_flagged_op(&d.body, &self.op_side_effect_or_overridable)
                    && !Self::expr_has_unsafe_local_or_multiset(&d.body, env);
                let mut extra_guards: Vec<String> = Vec::new();
                let mut fastval_flag_terms: Vec<String> = Vec::new();

                let _ = writeln!(
                    self.out,
                    "{indent}let {cell}: &'a std::cell::Cell<Option<eistla_ir::AVal<'a>>> = bump.alloc_cell(None);"
                );
                let _ = writeln!(self.out, "{indent}let _ = {cell};");

                // Collect referenced free locals inside `&d.body` that come from `env`.
                let free_locals = collect_free_locals_in_env(&d.body, env);
                let mut helper_params: Vec<(String, String)> = Vec::new();
                let mut call_args: Vec<(String, String)> = Vec::new();
                let mut helper_env = LocalEnv::new();

                for lid in free_locals {
                    match env.bindings.get(&lid).cloned() {
                        Some(LocalVarRepr::AValExpr(expr_str)) => {
                            let p = format!("_hl_{}", lid.0);
                            helper_params.push((p.clone(), "eistla_ir::AVal<'a>".to_owned()));
                            call_args.push((expr_str, "eistla_ir::AVal<'a>".to_owned()));
                            helper_env.bind_aval(lid, p);
                        }
                        Some(LocalVarRepr::FastValExpr(expr_str)) => {
                            if !env.closure_cids.contains_key(&lid) {
                                let f_term = self.fastval_memo_safe_expr(&expr_str, mode);
                                if !fastval_flag_terms.contains(&f_term) {
                                    fastval_flag_terms.push(f_term);
                                }
                            }
                            let p = format!("_hlf_{}", lid.0);
                            helper_params.push((p.clone(), "FastVal<'a>".to_owned()));
                            call_args.push((expr_str, "FastVal<'a>".to_owned()));
                            helper_env.bind_fastval(lid, p);
                        }
                        Some(LocalVarRepr::LazyHelper {
                            cell: outer_cell,
                            helper_fn: outer_hfn,
                            captured_args: outer_caps,
                            memo_guard_in_pure: outer_pure_m,
                            memo_guard_in_act: outer_act_m,
                            memo_flag: outer_flag,
                            thunk_cid: outer_tcid,
                            body_ptr: outer_bp,
                            is_pure_total: outer_pure_t,
                        }) => {
                            if outer_pure_m == "false" || outer_act_m == "false" {
                                has_prime = true;
                            } else if outer_pure_m != "true" {
                                for piece in outer_pure_m.split(" && ") {
                                    if !extra_guards.iter().any(|g| g == piece) {
                                        extra_guards.push(piece.to_owned());
                                    }
                                }
                            }
                            let forwarded_flag = if let Some(oflag) = outer_flag {
                                let mf_p = format!("_hm_{}", lid.0);
                                helper_params.push((mf_p.clone(), "bool".to_owned()));
                                call_args.push((oflag.clone(), "bool".to_owned()));
                                if !fastval_flag_terms.contains(&oflag) {
                                    fastval_flag_terms.push(oflag);
                                }
                                Some(mf_p)
                            } else {
                                None
                            };
                            let mut outer_caps_in_helper = Vec::new();
                            for (idx, (carg_expr, cty)) in outer_caps.into_iter().enumerate() {
                                let cp = format!("_hoc_{}_{idx}", lid.0);
                                helper_params.push((cp.clone(), cty.clone()));
                                call_args.push((carg_expr, cty.clone()));
                                outer_caps_in_helper.push((cp, cty));
                            }
                            let cell_p = format!("_hcell_{}", lid.0);
                            helper_params.push((
                                cell_p.clone(),
                                "&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>".to_owned(),
                            ));
                            call_args.push((
                                outer_cell,
                                "&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>".to_owned(),
                            ));
                            helper_env.bind_lazy(
                                lid,
                                LocalVarRepr::LazyHelper {
                                    cell: cell_p,
                                    helper_fn: outer_hfn,
                                    captured_args: outer_caps_in_helper,
                                    memo_guard_in_pure: outer_pure_m,
                                    memo_guard_in_act: outer_act_m,
                                    memo_flag: forwarded_flag,
                                    thunk_cid: outer_tcid,
                                    body_ptr: outer_bp,
                                    is_pure_total: outer_pure_t,
                                },
                            );
                        }
                        None => {}
                    }
                }

                let memo_flag = if !has_prime && !fastval_flag_terms.is_empty() {
                    let mf = self.fresh_tmp("_letm");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {mf}: bool = {};",
                        fastval_flag_terms.join(" && ")
                    );
                    Some(mf)
                } else {
                    None
                };

                let mut pure_parts: Vec<String> = Vec::new();
                for oid in &overridable_ops {
                    let cond = format!("ctx.can_memo_arg(OpId({}), false)", oid.0);
                    if !pure_parts.contains(&cond) {
                        pure_parts.push(cond);
                    }
                }
                for g in &extra_guards {
                    if !pure_parts.contains(g) {
                        pure_parts.push(g.clone());
                    }
                }
                let memo_guard_in_pure = if has_prime {
                    "false".to_owned()
                } else if pure_parts.is_empty() {
                    "true".to_owned()
                } else {
                    pure_parts.join(" && ")
                };
                let memo_guard_in_act = if has_prime {
                    "false".to_owned()
                } else if pure_parts.is_empty() {
                    "!solver.is_init".to_owned()
                } else {
                    format!("!solver.is_init && {}", pure_parts.join(" && "))
                };

                // Emit `pub(super) fn fast_let_helper_*` once into `self.let_helper_cgu[helper_bucket]`.
                let saved_out = std::mem::take(&mut self.out);
                let _ = writeln!(
                    self.out,
                    "#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                );
                let _ = write!(
                    self.out,
                    "pub(super) fn {helper_fn_name}<'a>(\n    eval: &{sname},\n    ctx: &'a eistla_runtime::FastEvalCtx<'_>,\n    bump: &'a eistla_ir::Bump,\n    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,\n    sv: &FastStateView<'_, 'a>,\n    in_prime: bool,\n    cell: Option<&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>>,\n"
                );
                for (pname, pty) in &helper_params {
                    let _ = writeln!(self.out, "    {pname}: {pty},");
                }
                let _ = writeln!(
                    self.out,
                    "    span: Span,\n    depth: usize,\n) -> EvalResult<eistla_ir::AVal<'a>> {{"
                );
                let _ = writeln!(
                    self.out,
                    "    if let Some(c) = cell && let Some(_hit) = c.get() {{ return Ok(_hit); }}"
                );
                let _ = writeln!(
                    self.out,
                    "    if depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                );
                let res_var = self.emit_aval_expr(
                    &d.body,
                    &mut helper_env,
                    EvalMode::Pure {
                        sv: "sv",
                        in_prime: "in_prime",
                    },
                    "cache.as_deref_mut()",
                    "depth",
                    "    ",
                );
                let _ = writeln!(
                    self.out,
                    "    if let Some(c) = cell {{ c.set(Some({res_var})); }}"
                );
                let _ = writeln!(self.out, "    Ok({res_var})");
                let _ = writeln!(self.out, "}}\n");
                let helper_src = std::mem::replace(&mut self.out, saved_out);
                self.let_helper_cgu[helper_bucket].push_str(&helper_src);
                env.bind_lazy(
                    d.local,
                    LocalVarRepr::LazyHelper {
                        cell,
                        helper_fn,
                        captured_args: call_args,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag,
                        thunk_cid,
                        body_ptr: std::ptr::from_ref::<HirExpr>(&d.body),
                        is_pure_total,
                    },
                );
            } else {
                let ptr = std::ptr::from_ref::<LocalOpDef>(d) as usize;
                let cid = self.closure_by_ptr.get(&ptr).copied().unwrap_or(0);
                self.mark_closure_used(cid);
                let sibs = self.closures[cid].sibling_closures.clone();
                if sibs.len() >= 2 {
                    if !bound_siblings.contains(&d.local) {
                        let cap_vec = self.emit_capture_vec_expr(env, mode, indent);
                        let cap_slice = self.fresh_tmp("_cap_sl");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {cap_slice} = bump.alloc_slice_copy(&{cap_vec});"
                        );
                        for &(sib_lid, sib_cid) in &sibs {
                            self.mark_closure_used(sib_cid);
                            bound_siblings.insert(sib_lid);
                            let cname = self.fresh_tmp(&format!("_lfn_{}", sib_lid.0));
                            let _ = writeln!(
                                self.out,
                                "{indent}let {cname} = FastVal::Callable(FastCallable::Closure {{ id: {sib_cid}, captured: {cap_slice} }});"
                            );
                            env.bind_closure_fastval(sib_lid, cname, sib_cid);
                        }
                    }
                } else {
                    let cap_vec = self.emit_capture_vec_expr(env, mode, indent);
                    let cap_slice = self.fresh_tmp("_cap_sl");
                    let cname = self.fresh_tmp(&format!("_lfn_{}", d.local.0));
                    let _ = writeln!(
                        self.out,
                        "{indent}let {cap_slice} = bump.alloc_slice_copy(&{cap_vec});"
                    );
                    let _ = writeln!(
                        self.out,
                        "{indent}let {cname} = FastVal::Callable(FastCallable::Closure {{ id: {cid}, captured: {cap_slice} }});"
                    );
                    env.bind_closure_fastval(d.local, cname, cid);
                }
            }
        }
    }

    const fn mode_in_prime_expr(mode: EvalMode) -> &'static str {
        match mode {
            EvalMode::Pure { in_prime, .. } => in_prime,
            EvalMode::Action { in_prime } => {
                if in_prime {
                    "true"
                } else {
                    "false"
                }
            }
        }
    }

    fn lazy_helper_thunk_memo_expr(
        mode: EvalMode,
        cell: &str,
        memo_guard_in_pure: &str,
        memo_guard_in_act: &str,
        memo_flag: Option<&str>,
    ) -> String {
        let mc = Self::memo_cond_for_mode(mode, memo_guard_in_pure, memo_guard_in_act, memo_flag);
        if mc == "false" {
            "None".to_owned()
        } else if mc == "true" {
            format!("Some({cell})")
        } else {
            format!("if {mc} {{ Some({cell}) }} else {{ None }}")
        }
    }

    fn try_emit_inline_capture_slice(
        &mut self,
        lids: &[LocalId],
        env: &LocalEnv,
        indent: &str,
        prefix: &str,
    ) -> Option<String> {
        let mut items = Vec::with_capacity(lids.len());
        for &lid in lids {
            match env.bindings.get(&lid) {
                Some(LocalVarRepr::AValExpr(e)) => {
                    items.push(format!("(LocalId({}), FastVal::Val({e}))", lid.0));
                }
                Some(LocalVarRepr::FastValExpr(e)) => {
                    items.push(format!("(LocalId({}), {e})", lid.0));
                }
                Some(LocalVarRepr::LazyHelper { .. }) => return None,
                None => {}
            }
        }
        if items.is_empty() {
            return Some("&[]".to_owned());
        }
        let sl = self.fresh_tmp(prefix);
        let _ = writeln!(
            self.out,
            "{indent}let {sl} = bump.alloc_slice_copy(&[{}]);",
            items.join(", ")
        );
        Some(sl)
    }

    fn emit_lazy_helper_capture_slice(
        &mut self,
        target_lid: LocalId,
        env: &LocalEnv,
        mode: EvalMode,
        indent: &str,
    ) -> String {
        let prefix_len = env
            .order
            .iter()
            .position(|&lid| lid == target_lid)
            .unwrap_or(env.order.len());
        if prefix_len == 0 {
            return "&[]".to_owned();
        }
        if let Some(sl) =
            self.try_emit_inline_capture_slice(&env.order[..prefix_len], env, indent, "_thsl")
        {
            return sl;
        }
        let vname = self.fresh_tmp("_caps");
        let _ = writeln!(
            self.out,
            "{indent}let mut {vname}: Vec<(LocalId, FastVal<'a>)> = Vec::with_capacity({prefix_len});"
        );
        for &lid in &env.order[..prefix_len] {
            if let Some(repr) = env.bindings.get(&lid).cloned() {
                match repr {
                    LocalVarRepr::AValExpr(e) => {
                        let _ = writeln!(
                            self.out,
                            "{indent}{vname}.push((LocalId({}), FastVal::Val({e})));",
                            lid.0
                        );
                    }
                    LocalVarRepr::FastValExpr(e) => {
                        let _ =
                            writeln!(self.out, "{indent}{vname}.push((LocalId({}), {e}));", lid.0);
                    }
                    LocalVarRepr::LazyHelper {
                        cell,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag,
                        thunk_cid,
                        ..
                    } => {
                        self.mark_closure_used(thunk_cid);
                        let cslice = self.fresh_tmp("_thc");
                        let memo_expr = Self::lazy_helper_thunk_memo_expr(
                            mode,
                            &cell,
                            &memo_guard_in_pure,
                            &memo_guard_in_act,
                            memo_flag.as_deref(),
                        );
                        let ip_expr = Self::mode_in_prime_expr(mode);
                        let _ = writeln!(
                            self.out,
                            "{indent}let {cslice} = bump.alloc_slice_copy(&{vname});"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}{vname}.push((LocalId({}), FastVal::Thunk {{ id: {thunk_cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}));",
                            lid.0
                        );
                    }
                }
            }
        }
        let sl = self.fresh_tmp("_thsl");
        let _ = writeln!(
            self.out,
            "{indent}let {sl} = bump.alloc_slice_copy(&{vname});"
        );
        sl
    }

    fn emit_capture_vec_expr(&mut self, env: &LocalEnv, mode: EvalMode, indent: &str) -> String {
        if env.order.is_empty() {
            return "Vec::<(LocalId, FastVal<'a>)>::new()".to_owned();
        }
        let vname = self.fresh_tmp("_caps");
        let _ = writeln!(
            self.out,
            "{indent}let mut {vname}: Vec<(LocalId, FastVal<'a>)> = Vec::with_capacity({});",
            env.order.len()
        );
        for &lid in &env.order {
            if let Some(repr) = env.bindings.get(&lid).cloned() {
                match repr {
                    LocalVarRepr::AValExpr(e) => {
                        let _ = writeln!(
                            self.out,
                            "{indent}{vname}.push((LocalId({}), FastVal::Val({e})));",
                            lid.0
                        );
                    }
                    LocalVarRepr::FastValExpr(e) => {
                        let _ =
                            writeln!(self.out, "{indent}{vname}.push((LocalId({}), {e}));", lid.0);
                    }
                    LocalVarRepr::LazyHelper {
                        cell,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag,
                        thunk_cid,
                        ..
                    } => {
                        self.mark_closure_used(thunk_cid);
                        let cslice = self.fresh_tmp("_thc");
                        let memo_expr = Self::lazy_helper_thunk_memo_expr(
                            mode,
                            &cell,
                            &memo_guard_in_pure,
                            &memo_guard_in_act,
                            memo_flag.as_deref(),
                        );
                        let ip_expr = Self::mode_in_prime_expr(mode);
                        let _ = writeln!(
                            self.out,
                            "{indent}let {cslice} = bump.alloc_slice_copy(&{vname});"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}{vname}.push((LocalId({}), FastVal::Thunk {{ id: {thunk_cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}));",
                            lid.0
                        );
                    }
                }
            }
        }
        vname
    }

    fn emit_closure_capture_slice(
        &mut self,
        cid: usize,
        env: &LocalEnv,
        mode: EvalMode,
        indent: &str,
    ) -> String {
        if self.closures[cid].captured.is_empty() || env.order.is_empty() {
            return "&[]".to_owned();
        }
        if let Some(sl) = self.try_emit_inline_capture_slice(&env.order, env, indent, "_ccap") {
            return sl;
        }
        let cap_vec = self.emit_capture_vec_expr(env, mode, indent);
        let sl = self.fresh_tmp("_ccap");
        let _ = writeln!(
            self.out,
            "{indent}let {sl} = bump.alloc_slice_copy(&{cap_vec});"
        );
        sl
    }

    fn expr_has_prime_enabled_or_local_call(expr: &HirExpr) -> bool {
        let mut bad = matches!(
            expr,
            HirExpr::Prime(_, _)
                | HirExpr::Unchanged(_, _)
                | HirExpr::Enabled(_, _)
                | HirExpr::LocalCall { .. }
        );
        if !bad {
            visit_expr_children(expr, &mut |c| {
                if !bad && Self::expr_has_prime_enabled_or_local_call(c) {
                    bad = true;
                }
            });
        }
        bad
    }

    fn arg_memo_guard_for_mode(&self, expr: &HirExpr, env: &LocalEnv, mode: EvalMode) -> String {
        let (has_prime, overridable_ops) = self.analyze_let_memo_safety(expr, None);
        if has_prime || Self::expr_has_prime_enabled_or_local_call(expr) {
            return "false".to_owned();
        }
        let mode_cond = match mode {
            EvalMode::Pure { sv, in_prime } => {
                if in_prime == "true" {
                    return "false".to_owned();
                } else if in_prime == "false" {
                    format!("{sv}.has_complete_cur()")
                } else {
                    format!("!{in_prime} && {sv}.has_complete_cur()")
                }
            }
            EvalMode::Action { in_prime: true } => return "false".to_owned(),
            EvalMode::Action { in_prime: false } => "!solver.is_init".to_owned(),
        };
        let mut parts: Vec<String> = Vec::new();
        for oid in overridable_ops {
            let cond = format!("ctx.op_is_state_or_const(OpId({}))", oid.0);
            if !parts.contains(&cond) {
                parts.push(cond);
            }
        }
        for &lid in &env.order {
            if !crate::opt::expr_uses_local(expr, lid) {
                continue;
            }
            match env.bindings.get(&lid) {
                Some(LocalVarRepr::FastValExpr(fv_expr)) => {
                    let f_term = self.fastval_memo_safe_expr(fv_expr, mode);
                    if !parts.contains(&f_term) {
                        parts.push(f_term);
                    }
                }
                Some(LocalVarRepr::LazyHelper {
                    memo_guard_in_pure,
                    memo_guard_in_act,
                    memo_flag,
                    ..
                }) => {
                    let lg = Self::memo_cond_for_mode(
                        mode,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag.as_deref(),
                    );
                    if lg == "false" {
                        return "false".to_owned();
                    }
                    if lg != "true" {
                        for piece in lg.split(" && ") {
                            if !parts.iter().any(|p| p == piece) {
                                parts.push(piece.to_owned());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for piece in mode_cond.split(" && ") {
            if !parts.iter().any(|p| p == piece) {
                parts.push(piece.to_owned());
            }
        }
        if parts.is_empty() {
            "true".to_owned()
        } else {
            parts.join(" && ")
        }
    }

    fn emit_enabled_isolated_env(&mut self, env: &LocalEnv, indent: &str) -> LocalEnv {
        let mut sub_env = env.clone();
        sub_env.hoists.clear();
        sub_env.memo0_hoists.clear();
        sub_env.func_entry_vals.clear();
        let mut cell_remap: HashMap<String, String> = HashMap::new();
        let remap_cell = |this: &mut Self, old: &str, map: &mut HashMap<String, String>| {
            if let Some(existing) = map.get(old) {
                return existing.clone();
            }
            let rf = this.fresh_tmp("_encell");
            let _ = writeln!(
                this.out,
                "{indent}let {rf}: &'a std::cell::Cell<Option<eistla_ir::AVal<'a>>> = bump.alloc_cell(None);"
            );
            let _ = writeln!(this.out, "{indent}let _ = {rf};");
            map.insert(old.to_owned(), rf.clone());
            rf
        };
        let order = sub_env.order.clone();
        for lid in order {
            match sub_env.bindings.get_mut(&lid) {
                Some(LocalVarRepr::LazyHelper {
                    captured_args,
                    memo_guard_in_pure,
                    memo_guard_in_act,
                    memo_flag,
                    ..
                }) => {
                    "false".clone_into(memo_guard_in_pure);
                    "false".clone_into(memo_guard_in_act);
                    *memo_flag = None;
                    let mut fastval_remaps = Vec::new();
                    for (idx, (arg_expr, arg_ty)) in captured_args.iter_mut().enumerate() {
                        if arg_ty == "&'a std::cell::Cell<Option<eistla_ir::AVal<'a>>>" {
                            *arg_expr = remap_cell(self, arg_expr, &mut cell_remap);
                        } else if arg_ty == "FastVal<'a>" {
                            fastval_remaps.push((idx, arg_expr.clone()));
                        } else if arg_ty == "bool" {
                            "false".clone_into(arg_expr);
                        }
                    }
                    for (idx, old) in fastval_remaps {
                        let iso_fv = self.fresh_tmp("_enfv");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {iso_fv} = isolate_enabled_fast_val(bump, {old});"
                        );
                        captured_args[idx].0 = iso_fv;
                    }
                }
                Some(LocalVarRepr::FastValExpr(fv)) => {
                    let old = fv.clone();
                    let iso_fv = self.fresh_tmp("_enfv");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {iso_fv} = isolate_enabled_fast_val(bump, {old});"
                    );
                    *fv = iso_fv;
                }
                _ => {}
            }
        }
        sub_env
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_enabled_aval(
        &mut self,
        inner: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let (sv_expr, ip_expr, ce, d_expr) =
            self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
        let cur_buf = self.fresh_tmp("_enc");
        let found = self.fresh_tmp("_enf");
        let sp = span_expr(span);
        let sub_ce = match ip_expr {
            "true" => "None".to_owned(),
            "false" => ce,
            _ => format!("if {ip_expr} {{ None }} else {{ {ce} }}"),
        };
        let _ = writeln!(
            self.out,
            "{indent}let mut {cur_buf} = Vec::with_capacity(eval.spec.vars.len());"
        );
        let _ = writeln!(
            self.out,
            "{indent}{}.cur_slice_checked(&eval.spec, {ip_expr}, {sp}, &mut {cur_buf})?;",
            sv_expr.trim_start_matches('&')
        );
        let _ = writeln!(self.out, "{indent}let mut {found} = false;");
        let _ = writeln!(self.out, "{indent}{{");
        let inner_block_i = format!("{indent}    ");
        let mut sub_env = self.emit_enabled_isolated_env(env, &inner_block_i);
        let _ = writeln!(
            self.out,
            "{inner_block_i}let mut _sub = FastActSolver::new(eval, ctx, bump, {sub_ce}, false, &{cur_buf});"
        );
        let _ = writeln!(self.out, "{inner_block_i}_sub.depth = {d_expr};");
        let _ = writeln!(
            self.out,
            "{inner_block_i}let _en_res = (|| -> EvalResult<bool> {{"
        );
        let prev_in_enabled_act = self.in_enabled_act;
        self.in_enabled_act = true;
        self.emit_act_expr(
            inner,
            "_sub",
            &mut sub_env,
            &format!("{{ {found} = true; Ok(false) }}"),
            &format!("{indent}        "),
        );
        self.in_enabled_act = prev_in_enabled_act;
        let _ = writeln!(self.out, "{inner_block_i}}})()?;");
        let _ = writeln!(self.out, "{inner_block_i}let _ = _en_res;");
        let _ = writeln!(self.out, "{indent}}}");
        format!("eistla_ir::AVal::bool_val({found})")
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_op_call_aval(
        &mut self,
        op_id: OpId,
        args: &'a [HirExpr],
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let def = self.spec.op(op_id);
        let sp = span_expr(span);
        let first_order = def.params.iter().all(|p| p.arity == 0);

        if !self.has_compiled_fast_op(def) {
            let arg_vars =
                self.emit_bound_fast_args(args, env, mode, cache_expr, depth_expr, indent, "_fva");
            let (sv_expr, ip_expr, ce, d_expr) =
                self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
            let t = self.fresh_tmp("_tcall");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = eval.dispatch_op_fast(ctx, bump, {ce}, OpId({}), {sv_expr}, {ip_expr}, &[{}], {sp}, {d_expr} + 1)?;",
                op_id.0,
                arg_vars.join(", ")
            );
            return t;
        }

        if first_order && args.len() == def.params.len() {
            let can_const_fast = args.is_empty() && def.level == OpLevel::Constant;
            if can_const_fast {
                let t = self.fresh_tmp("_call");
                let fname = Self::fn_path_op(def);
                let op_name = escape_rust_str(&def.name);
                let inner = format!("{indent}    ");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = if let Some(_cv) = ctx.fast_const_op(OpId({})) {{ _cv }} else {{",
                    op_id.0
                );
                let (sv_expr, ip_expr, ce, d_expr) =
                    self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                let _ = writeln!(
                    self.out,
                    "{inner}fast_frame({fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, {sp}, {d_expr} + 1), \"{op_name}\", {sp})?"
                );
                let _ = writeln!(self.out, "{indent}}};");
                return t;
            }
            let lazy_plan = self.plan_lazy_op_call(op_id, args, env, true, false);
            let emit_compiled_call_with_vars = |this: &mut Self,
                                                call_indent: &str,
                                                arg_vars: &[String]|
             -> String {
                let (sv_expr, ip_expr, ce, d_expr) =
                    this.emit_split_sv_cache(mode, cache_expr, depth_expr, call_indent);
                let fname = Self::fn_path_op(def);
                let ct = this.fresh_tmp("_call");
                let op_name = escape_rust_str(&def.name);
                let _ = write!(
                    this.out,
                    "{call_indent}let {ct} = fast_frame({fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, "
                );
                for av in arg_vars {
                    let _ = write!(this.out, "{av}, ");
                }
                let _ = writeln!(this.out, "{sp}, {d_expr} + 1), \"{op_name}\", {sp})?;");
                ct
            };
            let emit_compiled_call = |this: &mut Self,
                                      call_env: &mut LocalEnv,
                                      call_indent: &str,
                                      arg_eval: &[ArgEval],
                                      eval_order: &[usize]|
             -> String {
                let mut arg_vars = vec![String::new(); args.len()];
                for (i, &ae) in arg_eval.iter().enumerate() {
                    if ae == ArgEval::SkipUnused {
                        "eistla_ir::AVal::bool_val(false)".clone_into(&mut arg_vars[i]);
                    }
                }
                for &i in eval_order {
                    arg_vars[i] = this.emit_aval_expr(
                        &args[i],
                        call_env,
                        mode,
                        cache_expr,
                        depth_expr,
                        call_indent,
                    );
                }
                emit_compiled_call_with_vars(this, call_indent, &arg_vars)
            };
            let emit_lazy_dyn_call = |this: &mut Self,
                                      call_env: &mut LocalEnv,
                                      call_indent: &str|
             -> String {
                let dargs = this.emit_lazy_dargs_call_inputs(
                    args,
                    call_env,
                    mode,
                    cache_expr,
                    depth_expr,
                    call_indent,
                );
                let da = this.fresh_tmp("_lzdargs");
                let _ = writeln!(this.out, "{call_indent}let {da} = [{}];", dargs.join(", "));
                let (sv_expr, ip_expr, ce, d_expr) =
                    this.emit_split_sv_cache(mode, cache_expr, depth_expr, call_indent);
                let ct = this.fresh_tmp("_lzdcall");
                let _ = writeln!(
                    this.out,
                    "{call_indent}let {ct} = eval.eval_op_dyn_with_dargs(ctx, bump, {ce}, OpId({}), &{da}, {sv_expr}, {ip_expr}, {sp}, {d_expr} + 1)?;",
                    op_id.0
                );
                ct
            };
            let emit_func_with_call = |this: &mut Self,
                                       call_env: &mut LocalEnv,
                                       call_indent: &str,
                                       pf: usize,
                                       pk: usize,
                                       pv: usize,
                                       func_first: bool|
             -> String {
                let (fv, kv) = if func_first {
                    let fv = this.emit_aval_expr(
                        &args[pf],
                        call_env,
                        mode,
                        cache_expr,
                        depth_expr,
                        call_indent,
                    );
                    let _ = writeln!(this.out, "{call_indent}{fv}.ensure_is_func({sp})?;");
                    let kv = this.emit_aval_expr(
                        &args[pk],
                        call_env,
                        mode,
                        cache_expr,
                        depth_expr,
                        call_indent,
                    );
                    (fv, kv)
                } else {
                    let kv = this.emit_aval_expr(
                        &args[pk],
                        call_env,
                        mode,
                        cache_expr,
                        depth_expr,
                        call_indent,
                    );
                    let fv = this.emit_aval_expr(
                        &args[pf],
                        call_env,
                        mode,
                        cache_expr,
                        depth_expr,
                        call_indent,
                    );
                    let _ = writeln!(this.out, "{call_indent}{fv}.ensure_is_func({sp})?;");
                    (fv, kv)
                };
                let kv_valid = this.fresh_tmp("_fwk");
                let _ = writeln!(
                    this.out,
                    "{call_indent}let {kv_valid} = {fv}.validate_func_with_key({kv}, ctx.shapes(), bump, {sp})?;"
                );
                let vv = this.emit_aval_expr(
                    &args[pv],
                    call_env,
                    mode,
                    cache_expr,
                    depth_expr,
                    call_indent,
                );
                let ft = this.fresh_tmp("_fw");
                let _ = writeln!(
                    this.out,
                    "{call_indent}let {ft} = {fv}.func_with_validated({kv_valid}, {vv}, ctx.shapes(), bump, {sp})?;"
                );
                ft
            };
            match lazy_plan {
                LazyCallPlan::EagerCompiled {
                    arg_eval,
                    eval_order,
                } => emit_compiled_call(self, env, indent, &arg_eval, &eval_order),
                LazyCallPlan::LazyDynamic => {
                    let mut all_ok = !self.op_may_prime_param[usize::from(op_id.0)];
                    let mut guards: Vec<String> = Vec::new();
                    let mut cell_checks: Vec<(usize, String, String)> = Vec::new();
                    if def.overridable {
                        guards.push(format!("ctx.resolve_op(OpId({0})) == OpId({0})", op_id.0));
                    }
                    for (i, a) in args.iter().enumerate() {
                        let is_risky = !Self::arg_is_pure_total(a, env);
                        if is_risky {
                            if let HirExpr::LocalVar { local, .. } = a
                                && let Some(LocalVarRepr::LazyHelper {
                                    cell,
                                    memo_guard_in_pure,
                                    memo_guard_in_act,
                                    memo_flag,
                                    ..
                                }) = env.bindings.get(local)
                            {
                                let mc = Self::memo_cond_for_mode(
                                    mode,
                                    memo_guard_in_pure,
                                    memo_guard_in_act,
                                    memo_flag.as_deref(),
                                );
                                if mc == "false" {
                                    all_ok = false;
                                    break;
                                }
                                if mc != "true" {
                                    for part in mc.split(" && ") {
                                        if !guards.iter().any(|g| g == part) {
                                            guards.push(part.to_owned());
                                        }
                                    }
                                }
                                let cv = self.fresh_tmp(&format!("_cv_{i}"));
                                cell_checks.push((i, cell.clone(), cv));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if all_ok && !cell_checks.is_empty() {
                        let mut cond_parts = guards;
                        for (_, cell, cv) in &cell_checks {
                            cond_parts.push(format!("let Some({cv}) = {cell}.get()"));
                        }
                        let cond = cond_parts.join(" && ");
                        let t = self.fresh_tmp("_cfw");
                        let inner = format!("{indent}    ");
                        let _ = writeln!(self.out, "{indent}let {t} = if {cond} {{");
                        let mut cached_by_idx = vec![None; args.len()];
                        for (i, _, cv) in cell_checks {
                            cached_by_idx[i] = Some(cv);
                        }
                        let mut arg_vars = Vec::with_capacity(args.len());
                        let mut c_env = env.clone();
                        for (i, a) in args.iter().enumerate() {
                            if let Some(cv) = cached_by_idx[i].take() {
                                arg_vars.push(cv);
                            } else {
                                arg_vars.push(self.emit_aval_expr(
                                    a, &mut c_env, mode, cache_expr, depth_expr, &inner,
                                ));
                            }
                        }
                        let (sv_expr, ip_expr, ce, d_expr) =
                            self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                        let fname = Self::fn_path_op(def);
                        let op_name = escape_rust_str(&def.name);
                        let _ = write!(
                            self.out,
                            "{inner}fast_frame({fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, "
                        );
                        for av in &arg_vars {
                            let _ = write!(self.out, "{av}, ");
                        }
                        let _ = writeln!(self.out, "{sp}, {d_expr} + 1), \"{op_name}\", {sp})?");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let dt = emit_lazy_dyn_call(self, env, &inner);
                        let _ = writeln!(self.out, "{inner}{dt}");
                        let _ = writeln!(self.out, "{indent}}};");
                        t
                    } else if self.can_emit_lazy_fast_op(op_id)
                        && args.len() == def.params.len()
                        && args
                            .iter()
                            .all(|a| !matches!(a, HirExpr::OpRef { .. } | HirExpr::Lambda { .. }))
                    {
                        self.mark_lazy_fast_op_used(op_id);
                        let t = self.fresh_tmp("_lzf");
                        let inner = format!("{indent}    ");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = if ctx.resolve_op(OpId({0})) == OpId({0}) {{",
                            op_id.0
                        );
                        let mut f_env = env.clone();
                        let fv_args = self.emit_bound_fast_args(
                            args, &mut f_env, mode, cache_expr, depth_expr, &inner, "_lzfv",
                        );
                        let (sv_expr, ip_expr, ce, d_expr) =
                            self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                        let fname = Self::fn_path_op_lazy(def);
                        let op_name = escape_rust_str(&def.name);
                        let ct = self.fresh_tmp("_lzfc");
                        let _ = writeln!(
                            self.out,
                            "{inner}let {ct} = fast_frame({fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, {}, {sp}, {d_expr} + 1), \"{op_name}\", {sp})?;",
                            fv_args.join(", ")
                        );
                        let _ = writeln!(self.out, "{inner}{ct}");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let dt = emit_lazy_dyn_call(self, env, &inner);
                        let _ = writeln!(self.out, "{inner}{dt}");
                        let _ = writeln!(self.out, "{indent}}};");
                        t
                    } else {
                        emit_lazy_dyn_call(self, env, indent)
                    }
                }
                LazyCallPlan::CompiledUnlessOverridden {
                    guard_ops,
                    require_complete_cur,
                    arg_eval,
                    eval_order,
                } => {
                    if require_complete_cur
                        && matches!(
                            mode,
                            EvalMode::Pure {
                                in_prime: "true",
                                ..
                            } | EvalMode::Action { in_prime: true }
                        )
                    {
                        emit_lazy_dyn_call(self, env, indent)
                    } else {
                        let t = self.fresh_tmp("_ovcall");
                        let inner = format!("{indent}    ");
                        let mut cond_parts: Vec<String> = guard_ops
                            .iter()
                            .map(|g| format!("ctx.resolve_op(OpId({0})) == OpId({0})", g.0))
                            .collect();
                        if require_complete_cur
                            && let Some(cur_guard) = Self::complete_cur_guard_expr(mode)
                        {
                            cond_parts.push(cur_guard);
                        }
                        let cond = cond_parts.join(" && ");
                        let _ = writeln!(self.out, "{indent}let {t} = if {cond} {{");
                        let mut c_env = env.clone();
                        let ct =
                            emit_compiled_call(self, &mut c_env, &inner, &arg_eval, &eval_order);
                        let _ = writeln!(self.out, "{inner}{ct}");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let dt = emit_lazy_dyn_call(self, env, &inner);
                        let _ = writeln!(self.out, "{inner}{dt}");
                        let _ = writeln!(self.out, "{indent}}};");
                        t
                    }
                }
                LazyCallPlan::FuncWith {
                    pf,
                    pk,
                    pv,
                    func_first,
                    guard_op: None,
                } => emit_func_with_call(self, env, indent, pf, pk, pv, func_first),
                LazyCallPlan::FuncWith {
                    pf,
                    pk,
                    pv,
                    func_first,
                    guard_op: Some(gid),
                } => {
                    let t = self.fresh_tmp("_fwov");
                    let inner = format!("{indent}    ");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if ctx.resolve_op(OpId({0})) == OpId({0}) {{",
                        gid.0
                    );
                    let mut fw_env = env.clone();
                    let ct = emit_func_with_call(self, &mut fw_env, &inner, pf, pk, pv, func_first);
                    let _ = writeln!(self.out, "{inner}{ct}");
                    let _ = writeln!(self.out, "{indent}}} else {{");
                    let dt = emit_lazy_dyn_call(self, env, &inner);
                    let _ = writeln!(self.out, "{inner}{dt}");
                    let _ = writeln!(self.out, "{indent}}};");
                    t
                }
                LazyCallPlan::SpeculativeCompiled {
                    guard_ops,
                    require_complete_cur,
                    fastval_guards,
                    arg_eval,
                    eval_order,
                } => {
                    let cur_blocked =
                        require_complete_cur && Self::complete_cur_guard_expr(mode).is_none();
                    if cur_blocked {
                        emit_lazy_dyn_call(self, env, indent)
                    } else if let Some(memo_checks) =
                        Self::speculative_memo_checks(args, &arg_eval, env, mode)
                    {
                        let t = self.fresh_tmp("_spcall");
                        let inner = format!("{indent}    ");
                        let arg_vars = self.emit_speculative_arg_guard(
                            &guard_ops,
                            require_complete_cur,
                            &fastval_guards,
                            &memo_checks,
                            &arg_eval,
                            &eval_order,
                            args,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            indent,
                            &format!("let {t} = "),
                        );
                        let ct = emit_compiled_call_with_vars(self, &inner, &arg_vars);
                        let _ = writeln!(self.out, "{inner}{ct}");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let dt = emit_lazy_dyn_call(self, env, &inner);
                        let _ = writeln!(self.out, "{inner}{dt}");
                        let _ = writeln!(self.out, "{indent}}};");
                        t
                    } else {
                        emit_lazy_dyn_call(self, env, indent)
                    }
                }
            }
        } else {
            let arg_vars =
                self.emit_bound_fast_args(args, env, mode, cache_expr, depth_expr, indent, "_hva");
            let (sv_expr, ip_expr, ce, d_expr) =
                self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
            let fname = Self::fn_path_op(def);
            let t = self.fresh_tmp("_hcall");
            let op_name = escape_rust_str(&def.name);
            let _ = write!(
                self.out,
                "{indent}let {t} = fast_frame({fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, "
            );
            for av in &arg_vars {
                let _ = write!(self.out, "{av}, ");
            }
            let _ = writeln!(self.out, "{sp}, {d_expr} + 1), \"{op_name}\", {sp})?;");
            t
        }
    }

    fn collect_pattern_locals(pat: &BinderPattern, out: &mut Vec<LocalId>) {
        match pat {
            BinderPattern::Single(id) => out.push(*id),
            BinderPattern::Tuple(ids) => out.extend_from_slice(ids),
        }
    }

    fn expr_has_unsafe_env_local(expr: &HirExpr, env: &LocalEnv, allow_locals: &[LocalId]) -> bool {
        match expr {
            HirExpr::LocalVar { local, .. } => {
                !allow_locals.contains(local)
                    && !matches!(
                        env.bindings.get(local),
                        Some(
                            LocalVarRepr::AValExpr(_)
                                | LocalVarRepr::LazyHelper {
                                    is_pure_total: true,
                                    ..
                                }
                        )
                    )
            }
            HirExpr::LocalCall { .. } | HirExpr::Let { .. } | HirExpr::Lambda { .. } => true,
            HirExpr::Forall { binders, body, .. }
            | HirExpr::Exists { binders, body, .. }
            | HirExpr::SetMap {
                binders,
                expr: body,
                ..
            }
            | HirExpr::FuncCtor { binders, body, .. } => {
                let mut inner = allow_locals.to_vec();
                for b in binders {
                    if Self::expr_has_unsafe_env_local(&b.set, env, &inner) {
                        return true;
                    }
                    Self::collect_pattern_locals(&b.pattern, &mut inner);
                }
                Self::expr_has_unsafe_env_local(body, env, &inner)
            }
            HirExpr::SetFilter {
                binder, pred: body, ..
            }
            | HirExpr::Choose { binder, body, .. } => {
                if Self::expr_has_unsafe_env_local(&binder.set, env, allow_locals) {
                    return true;
                }
                let mut inner = allow_locals.to_vec();
                Self::collect_pattern_locals(&binder.pattern, &mut inner);
                Self::expr_has_unsafe_env_local(body, env, &inner)
            }
            _ => {
                let mut bad = false;
                visit_expr_children(expr, &mut |c| {
                    if !bad && Self::expr_has_unsafe_env_local(c, env, allow_locals) {
                        bad = true;
                    }
                });
                bad
            }
        }
    }

    fn expr_has_unsafe_local_or_multiset(expr: &HirExpr, env: &LocalEnv) -> bool {
        match expr {
            HirExpr::LocalVar { local, .. } => !matches!(
                env.bindings.get(local),
                Some(
                    LocalVarRepr::AValExpr(_)
                        | LocalVarRepr::LazyHelper {
                            is_pure_total: true,
                            ..
                        }
                )
            ),
            HirExpr::SetEnum(items, _) => {
                items.len() > 1
                    || items
                        .iter()
                        .any(|it| Self::expr_has_unsafe_local_or_multiset(it, env))
            }
            _ => {
                let mut bad = false;
                visit_expr_children(expr, &mut |c| {
                    if !bad && Self::expr_has_unsafe_local_or_multiset(c, env) {
                        bad = true;
                    }
                });
                bad
            }
        }
    }

    fn arg_is_pure_total(expr: &HirExpr, env: &LocalEnv) -> bool {
        !expr_can_fail_or_side_fx(expr, None) && !Self::expr_has_unsafe_local_or_multiset(expr, env)
    }

    fn enqueue_referenced_lazy_helpers(
        expr: &HirExpr,
        env: &LocalEnv,
        reject_fast_val: bool,
        fastval_guards: &mut Vec<String>,
        work: &mut VecDeque<*const HirExpr>,
    ) -> bool {
        let mut safe = true;
        match expr {
            HirExpr::LocalVar { local, .. } => match env.bindings.get(local) {
                Some(LocalVarRepr::LazyHelper { body_ptr, .. }) => {
                    work.push_back(*body_ptr);
                }
                Some(LocalVarRepr::FastValExpr(fv_expr))
                    if reject_fast_val && !fastval_guards.contains(fv_expr) =>
                {
                    fastval_guards.push(fv_expr.clone());
                }
                _ => {}
            },
            HirExpr::LocalCall { local, .. } => match env.bindings.get(local) {
                Some(LocalVarRepr::LazyHelper { body_ptr, .. }) => {
                    work.push_back(*body_ptr);
                }
                Some(LocalVarRepr::FastValExpr(_)) if reject_fast_val => {
                    return false;
                }
                _ => {}
            },
            _ => {}
        }
        visit_expr_children(expr, &mut |c| {
            if safe
                && !Self::enqueue_referenced_lazy_helpers(
                    c,
                    env,
                    reject_fast_val,
                    fastval_guards,
                    work,
                )
            {
                safe = false;
            }
        });
        safe
    }

    fn arg_safe_for_speculative(
        &self,
        expr: &'a HirExpr,
        env: &LocalEnv,
        is_unscheduled: bool,
        fastval_guards: &mut Vec<String>,
    ) -> bool {
        let mut visited: HashSet<*const HirExpr> = HashSet::new();
        let mut work: VecDeque<*const HirExpr> = VecDeque::new();
        work.push_back(std::ptr::from_ref::<HirExpr>(expr));
        let reject_fast_val = self.spec_has_observable_fx || is_unscheduled;
        while let Some(ptr) = work.pop_front() {
            if !visited.insert(ptr) {
                continue;
            }
            // SAFETY: `expr` and every `LocalVarRepr::LazyHelper::body_ptr` point into `&'a CompiledSpec`.
            let cur = unsafe { &*ptr };
            if is_unscheduled
                && (expr_has_huge_set_ctor(cur, self.spec)
                    || expr_calls_flagged_op(cur, &self.op_has_huge_set_ctor))
            {
                return false;
            }
            if expr_has_direct_side_effect(cur) {
                return false;
            }
            if self.spec_has_observable_fx
                && expr_calls_flagged_op(cur, &self.op_observable_fx_or_overridable)
            {
                return false;
            }
            if !Self::enqueue_referenced_lazy_helpers(
                cur,
                env,
                reject_fast_val,
                fastval_guards,
                &mut work,
            ) {
                return false;
            }
        }
        true
    }

    fn complete_cur_guard_expr(mode: EvalMode) -> Option<String> {
        match mode {
            EvalMode::Pure {
                sv,
                in_prime: "false",
            } => Some(format!("{sv}.has_complete_cur()")),
            EvalMode::Pure { sv, in_prime } => {
                Some(format!("!{in_prime} && {sv}.has_complete_cur()"))
            }
            EvalMode::Action { in_prime: false } => Some("!solver.is_init".to_owned()),
            EvalMode::Action { in_prime: true } => None,
        }
    }

    fn speculative_memo_checks(
        args: &[HirExpr],
        arg_eval: &[ArgEval],
        env: &LocalEnv,
        mode: EvalMode,
    ) -> Option<Vec<(usize, String)>> {
        let mut checks = Vec::new();
        for (i, &ae) in arg_eval.iter().enumerate() {
            if ae != ArgEval::EvalIfMemoized {
                continue;
            }
            let HirExpr::LocalVar { local, .. } = &args[i] else {
                return None;
            };
            let Some(LocalVarRepr::LazyHelper {
                cell,
                memo_guard_in_pure,
                memo_guard_in_act,
                memo_flag,
                ..
            }) = env.bindings.get(local)
            else {
                return None;
            };
            let memo_expr = Self::lazy_helper_thunk_memo_expr(
                mode,
                cell,
                memo_guard_in_pure,
                memo_guard_in_act,
                memo_flag.as_deref(),
            );
            if memo_expr == "None" {
                return None;
            }
            checks.push((i, memo_expr));
        }
        Some(checks)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_speculative_arg_guard(
        &mut self,
        guard_ops: &[OpId],
        require_complete_cur: bool,
        fastval_guards: &[String],
        memo_checks: &[(usize, String)],
        arg_eval: &[ArgEval],
        eval_order: &[usize],
        args: &'a [HirExpr],
        env: &LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        if_indent: &str,
        prefix: &str,
    ) -> Vec<String> {
        let mut arg_vars = vec![String::new(); args.len()];
        for (i, &ae) in arg_eval.iter().enumerate() {
            if ae == ArgEval::SkipUnused {
                "eistla_ir::AVal::bool_val(false)".clone_into(&mut arg_vars[i]);
            }
        }
        let mut cond_parts: Vec<String> = guard_ops
            .iter()
            .map(|g| format!("ctx.resolve_op(OpId({0})) == OpId({0})", g.0))
            .collect();
        if require_complete_cur && let Some(cur_guard) = Self::complete_cur_guard_expr(mode) {
            cond_parts.push(cur_guard);
        }
        for fv in fastval_guards {
            cond_parts.push(format!("matches!({fv}, FastVal::Val(_))"));
        }
        for (i, memo_expr) in memo_checks {
            let cv = self.fresh_tmp(&format!("_cv_{i}"));
            cond_parts.push(format!(
                "let Some({cv}) = ({memo_expr}).and_then(std::cell::Cell::get)"
            ));
            arg_vars[*i] = cv;
        }
        for &idx in eval_order {
            arg_vars[idx] = self.fresh_tmp(&format!("_cv_{idx}"));
        }
        if eval_order.is_empty() {
            let cond = if cond_parts.is_empty() {
                "true".to_owned()
            } else {
                cond_parts.join(" && ")
            };
            let _ = writeln!(self.out, "{if_indent}{prefix}if {cond} {{");
            return arg_vars;
        }
        let pat = if eval_order.len() == 1 {
            arg_vars[eval_order[0]].clone()
        } else {
            let parts: Vec<&str> = eval_order.iter().map(|&i| arg_vars[i].as_str()).collect();
            format!("({})", parts.join(", "))
        };
        let _ = write!(self.out, "{if_indent}{prefix}if ");
        if !cond_parts.is_empty() {
            let _ = write!(self.out, "{} && ", cond_parts.join(" && "));
        }
        let _ = writeln!(self.out, "let Some({pat}) = (|| -> EvalResult<_> {{");
        let clos_indent = format!("{if_indent}    ");
        let mut eval_vals = Vec::with_capacity(eval_order.len());
        for &idx in eval_order {
            let mut arg_env = env.clone();
            eval_vals.push(self.emit_aval_expr(
                &args[idx],
                &mut arg_env,
                mode,
                cache_expr,
                depth_expr,
                &clos_indent,
            ));
        }
        if eval_vals.len() == 1 {
            let _ = writeln!(self.out, "{clos_indent}Ok({})", eval_vals[0]);
        } else {
            let _ = writeln!(self.out, "{clos_indent}Ok(({}))", eval_vals.join(", "));
        }
        let _ = writeln!(self.out, "{if_indent}}})().ok() {{");
        arg_vars
    }

    fn merge_guard_ops(dst: &mut Vec<OpId>, src: &[OpId]) {
        for &op in src {
            if !dst.contains(&op) {
                dst.push(op);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn plan_lazy_op_call(
        &self,
        op_id: OpId,
        args: &'a [HirExpr],
        env: &LocalEnv,
        allow_func_with: bool,
        is_action_call: bool,
    ) -> LazyCallPlan {
        let def = self.spec.op(op_id);
        if !def.params.iter().all(|p| p.arity == 0) || args.len() != def.params.len() {
            return LazyCallPlan::EagerCompiled {
                arg_eval: vec![ArgEval::Eval; args.len()],
                eval_order: (0..args.len()).collect(),
            };
        }
        let is_risky: Vec<bool> = args
            .iter()
            .map(|a| !Self::arg_is_pure_total(a, env))
            .collect();
        if !is_risky.iter().any(|&r| r) {
            return LazyCallPlan::EagerCompiled {
                arg_eval: vec![ArgEval::Eval; args.len()],
                eval_order: (0..args.len()).collect(),
            };
        }
        if self.op_may_prime_param[usize::from(op_id.0)]
            || (is_action_call && args.iter().any(|a| self.expr_may_bind_vars(a, env)))
        {
            return LazyCallPlan::LazyDynamic;
        }

        let mut pure_total_args = vec![false; args.len()];
        let mut safe_locals = HashSet::new();
        for (j, a) in args.iter().enumerate() {
            if Self::arg_is_pure_total(a, env) {
                pure_total_args[j] = true;
                safe_locals.insert(def.params[j].local);
            }
        }
        let mut guard_ops = Vec::new();
        let mut require_complete_cur = false;
        let mut arg_eval = vec![ArgEval::Eval; args.len()];
        let mut unscheduled = Vec::new();
        let mut eval_order = Vec::with_capacity(args.len());
        for i in 0..args.len() {
            if is_risky[i]
                && let OpBody::Expr(body) = &def.body
                && !crate::opt::expr_uses_local(body, def.params[i].local)
            {
                arg_eval[i] = ArgEval::SkipUnused;
                if def.overridable && !guard_ops.contains(&op_id) {
                    guard_ops.push(op_id);
                }
            } else if !pure_total_args[i] {
                unscheduled.push(i);
            }
        }
        while !unscheduled.is_empty() {
            let mut progressed = false;
            let mut pos = 0;
            while pos < unscheduled.len() {
                let idx = unscheduled[pos];
                let mut visited = HashSet::new();
                let mut param_guards = Vec::new();
                let mut param_needs_cur = false;
                if self.op_param_is_unconditional_first(
                    op_id,
                    idx,
                    &safe_locals,
                    &mut visited,
                    is_action_call,
                    &mut param_guards,
                    &mut param_needs_cur,
                ) {
                    require_complete_cur |= param_needs_cur;
                    Self::merge_guard_ops(&mut guard_ops, &param_guards);
                    safe_locals.insert(def.params[idx].local);
                    eval_order.push(idx);
                    unscheduled.remove(pos);
                    progressed = true;
                    break;
                }
                pos += 1;
            }
            if !progressed {
                break;
            }
        }
        if unscheduled.is_empty() {
            for j in 0..args.len() {
                if pure_total_args[j] && arg_eval[j] == ArgEval::Eval {
                    eval_order.push(j);
                }
            }
            if guard_ops.is_empty() && !require_complete_cur {
                LazyCallPlan::EagerCompiled {
                    arg_eval,
                    eval_order,
                }
            } else {
                LazyCallPlan::CompiledUnlessOverridden {
                    guard_ops,
                    require_complete_cur,
                    arg_eval,
                    eval_order,
                }
            }
        } else if allow_func_with
            && def.params.len() == 3
            && let OpBody::Expr(body) = &def.body
            && let Some(m) = try_func_with(body)
            && let HirExpr::LocalVar { local: lf, .. } = m.func
            && let HirExpr::LocalVar { local: lk, .. } = m.key
            && let HirExpr::LocalVar { local: lv, .. } = m.val
            && let Some(pf) = def.params.iter().position(|p| p.local == *lf)
            && let Some(pk) = def.params.iter().position(|p| p.local == *lk)
            && let Some(pv) = def.params.iter().position(|p| p.local == *lv)
            && pf != pk
            && pf != pv
            && pk != pv
        {
            LazyCallPlan::FuncWith {
                pf,
                pk,
                pv,
                func_first: m.func_first,
                guard_op: if def.overridable { Some(op_id) } else { None },
            }
        } else if !args.is_empty() && matches!(def.body, OpBody::Expr(_)) {
            let mut spec_arg_eval = arg_eval.clone();
            let mut fastval_guards = Vec::new();
            for (i, a) in args.iter().enumerate() {
                if spec_arg_eval[i] == ArgEval::SkipUnused {
                    continue;
                }
                let is_unscheduled = unscheduled.contains(&i);
                if self.arg_safe_for_speculative(a, env, is_unscheduled, &mut fastval_guards) {
                    spec_arg_eval[i] = ArgEval::Eval;
                } else if is_unscheduled
                    && let HirExpr::LocalVar { local, .. } = a
                    && let Some(LocalVarRepr::LazyHelper {
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        ..
                    }) = env.bindings.get(local)
                    && !(memo_guard_in_pure == "false" && memo_guard_in_act == "false")
                {
                    spec_arg_eval[i] = ArgEval::EvalIfMemoized;
                } else {
                    return LazyCallPlan::LazyDynamic;
                }
            }
            if !spec_arg_eval.iter().any(|&ae| ae != ArgEval::SkipUnused) {
                return LazyCallPlan::LazyDynamic;
            }
            if def.overridable && !guard_ops.contains(&op_id) {
                guard_ops.push(op_id);
            }
            for (j, &is_pure) in pure_total_args.iter().enumerate() {
                if is_pure && spec_arg_eval[j] == ArgEval::Eval {
                    eval_order.push(j);
                }
            }
            for &j in &unscheduled {
                if spec_arg_eval[j] == ArgEval::Eval {
                    eval_order.push(j);
                }
            }
            LazyCallPlan::SpeculativeCompiled {
                guard_ops,
                require_complete_cur,
                fastval_guards,
                arg_eval: spec_arg_eval,
                eval_order,
            }
        } else {
            LazyCallPlan::LazyDynamic
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn op_param_is_unconditional_first(
        &self,
        op_id: OpId,
        param_idx: usize,
        safe_locals: &HashSet<LocalId>,
        visited: &mut HashSet<OpId>,
        is_action_call: bool,
        guard_ops: &mut Vec<OpId>,
        needs_complete_cur: &mut bool,
    ) -> bool {
        if !visited.insert(op_id) {
            return false;
        }
        let def = self.spec.op(op_id);
        let mut sub_guards = Vec::new();
        let mut sub_needs_cur = false;
        let ok = if let Some(p) = def.params.get(param_idx)
            && p.arity == 0
            && let OpBody::Expr(body) = &def.body
        {
            matches!(
                self.expr_evals_local_unconditionally_first(
                    body,
                    p.local,
                    safe_locals,
                    &[],
                    visited,
                    is_action_call,
                    &mut sub_guards,
                    &mut sub_needs_cur,
                ),
                UncondLocalEval::EvaluatedTargetFirst
            )
        } else {
            false
        };
        visited.remove(&op_id);
        if ok {
            *needs_complete_cur |= sub_needs_cur;
            if def.overridable && !guard_ops.contains(&op_id) {
                guard_ops.push(op_id);
            }
            Self::merge_guard_ops(guard_ops, &sub_guards);
        }
        ok
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn expr_evals_local_unconditionally_first(
        &self,
        expr: &'a HirExpr,
        target: LocalId,
        safe_locals: &HashSet<LocalId>,
        let_defs: &[(LocalId, Option<&'a HirExpr>)],
        visited: &mut HashSet<OpId>,
        is_action_call: bool,
        guard_ops: &mut Vec<OpId>,
        needs_complete_cur: &mut bool,
    ) -> UncondLocalEval {
        match expr {
            HirExpr::LocalVar { local, .. } => {
                if *local == target {
                    UncondLocalEval::EvaluatedTargetFirst
                } else if let Some(pos) = let_defs.iter().rposition(|(id, _)| id == local) {
                    match let_defs[pos].1 {
                        Some(def_body) => self.expr_evals_local_unconditionally_first(
                            def_body,
                            target,
                            safe_locals,
                            &let_defs[..pos],
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ),
                        None => UncondLocalEval::UnsafeOrNotFirst,
                    }
                } else if safe_locals.contains(local) {
                    UncondLocalEval::SafeTotalNoTarget
                } else {
                    UncondLocalEval::UnsafeOrNotFirst
                }
            }
            HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) => {
                UncondLocalEval::SafeTotalNoTarget
            }
            HirExpr::StateVar { .. } => {
                *needs_complete_cur = true;
                UncondLocalEval::SafeTotalNoTarget
            }
            HirExpr::UnaryOp { expr: inner, .. }
            | HirExpr::Not(inner, _)
            | HirExpr::Domain(inner, _)
            | HirExpr::Subset(inner, _)
            | HirExpr::BigUnion(inner, _)
            | HirExpr::FieldAccess { record: inner, .. }
            | HirExpr::Except { base: inner, .. } => {
                if self.expr_evals_local_unconditionally_first(
                    inner,
                    target,
                    safe_locals,
                    let_defs,
                    visited,
                    is_action_call,
                    guard_ops,
                    needs_complete_cur,
                ) == UncondLocalEval::EvaluatedTargetFirst
                {
                    UncondLocalEval::EvaluatedTargetFirst
                } else {
                    UncondLocalEval::UnsafeOrNotFirst
                }
            }
            HirExpr::And(items, _) | HirExpr::Or(items, _) => {
                items
                    .first()
                    .map_or(UncondLocalEval::UnsafeOrNotFirst, |first| {
                        if self.expr_evals_local_unconditionally_first(
                            first,
                            target,
                            safe_locals,
                            let_defs,
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ) == UncondLocalEval::EvaluatedTargetFirst
                        {
                            UncondLocalEval::EvaluatedTargetFirst
                        } else {
                            UncondLocalEval::UnsafeOrNotFirst
                        }
                    })
            }
            HirExpr::Implies(lhs, _, _)
            | HirExpr::Iff(lhs, _, _)
            | HirExpr::If { cond: lhs, .. } => {
                if self.expr_evals_local_unconditionally_first(
                    lhs,
                    target,
                    safe_locals,
                    let_defs,
                    visited,
                    is_action_call,
                    guard_ops,
                    needs_complete_cur,
                ) == UncondLocalEval::EvaluatedTargetFirst
                {
                    UncondLocalEval::EvaluatedTargetFirst
                } else {
                    UncondLocalEval::UnsafeOrNotFirst
                }
            }
            HirExpr::FuncApp { func, args, .. } => {
                match self.expr_evals_local_unconditionally_first(
                    func,
                    target,
                    safe_locals,
                    let_defs,
                    visited,
                    is_action_call,
                    guard_ops,
                    needs_complete_cur,
                ) {
                    UncondLocalEval::EvaluatedTargetFirst => UncondLocalEval::EvaluatedTargetFirst,
                    UncondLocalEval::SafeTotalNoTarget => {
                        for a in args {
                            match self.expr_evals_local_unconditionally_first(
                                a,
                                target,
                                safe_locals,
                                let_defs,
                                visited,
                                is_action_call,
                                guard_ops,
                                needs_complete_cur,
                            ) {
                                UncondLocalEval::EvaluatedTargetFirst => {
                                    return UncondLocalEval::EvaluatedTargetFirst;
                                }
                                UncondLocalEval::SafeTotalNoTarget => {}
                                UncondLocalEval::UnsafeOrNotFirst => {
                                    return UncondLocalEval::UnsafeOrNotFirst;
                                }
                            }
                        }
                        UncondLocalEval::UnsafeOrNotFirst
                    }
                    UncondLocalEval::UnsafeOrNotFirst => UncondLocalEval::UnsafeOrNotFirst,
                }
            }
            HirExpr::Case { arms, .. } => {
                arms.first()
                    .map_or(UncondLocalEval::UnsafeOrNotFirst, |(c0, _)| {
                        if self.expr_evals_local_unconditionally_first(
                            c0,
                            target,
                            safe_locals,
                            let_defs,
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ) == UncondLocalEval::EvaluatedTargetFirst
                        {
                            UncondLocalEval::EvaluatedTargetFirst
                        } else {
                            UncondLocalEval::UnsafeOrNotFirst
                        }
                    })
            }
            HirExpr::Choose { binder, .. } | HirExpr::SetFilter { binder, .. } => {
                if self.expr_evals_local_unconditionally_first(
                    &binder.set,
                    target,
                    safe_locals,
                    let_defs,
                    visited,
                    is_action_call,
                    guard_ops,
                    needs_complete_cur,
                ) == UncondLocalEval::EvaluatedTargetFirst
                {
                    UncondLocalEval::EvaluatedTargetFirst
                } else {
                    UncondLocalEval::UnsafeOrNotFirst
                }
            }
            HirExpr::Forall { binders, .. }
            | HirExpr::Exists { binders, .. }
            | HirExpr::SetMap { binders, .. }
            | HirExpr::FuncCtor { binders, .. } => {
                binders
                    .first()
                    .map_or(UncondLocalEval::UnsafeOrNotFirst, |b| {
                        if self.expr_evals_local_unconditionally_first(
                            &b.set,
                            target,
                            safe_locals,
                            let_defs,
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ) == UncondLocalEval::EvaluatedTargetFirst
                        {
                            UncondLocalEval::EvaluatedTargetFirst
                        } else {
                            UncondLocalEval::UnsafeOrNotFirst
                        }
                    })
            }
            HirExpr::SetEnum(items, _) => {
                for it in items {
                    match self.expr_evals_local_unconditionally_first(
                        it,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    ) {
                        UncondLocalEval::EvaluatedTargetFirst => {
                            return UncondLocalEval::EvaluatedTargetFirst;
                        }
                        UncondLocalEval::SafeTotalNoTarget => {}
                        UncondLocalEval::UnsafeOrNotFirst => {
                            return UncondLocalEval::UnsafeOrNotFirst;
                        }
                    }
                }
                if items.len() <= 1 {
                    UncondLocalEval::SafeTotalNoTarget
                } else {
                    UncondLocalEval::UnsafeOrNotFirst
                }
            }
            HirExpr::Tuple(items, _) => {
                for it in items {
                    match self.expr_evals_local_unconditionally_first(
                        it,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    ) {
                        UncondLocalEval::EvaluatedTargetFirst => {
                            return UncondLocalEval::EvaluatedTargetFirst;
                        }
                        UncondLocalEval::SafeTotalNoTarget => {}
                        UncondLocalEval::UnsafeOrNotFirst => {
                            return UncondLocalEval::UnsafeOrNotFirst;
                        }
                    }
                }
                UncondLocalEval::SafeTotalNoTarget
            }
            HirExpr::Cross(items, _) => {
                for it in items {
                    match self.expr_evals_local_unconditionally_first(
                        it,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    ) {
                        UncondLocalEval::EvaluatedTargetFirst => {
                            return UncondLocalEval::EvaluatedTargetFirst;
                        }
                        UncondLocalEval::SafeTotalNoTarget => {}
                        UncondLocalEval::UnsafeOrNotFirst => {
                            return UncondLocalEval::UnsafeOrNotFirst;
                        }
                    }
                }
                UncondLocalEval::UnsafeOrNotFirst
            }
            HirExpr::RecordCtor(fields, _) => {
                for (_, e) in fields {
                    match self.expr_evals_local_unconditionally_first(
                        e,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    ) {
                        UncondLocalEval::EvaluatedTargetFirst => {
                            return UncondLocalEval::EvaluatedTargetFirst;
                        }
                        UncondLocalEval::SafeTotalNoTarget => {}
                        UncondLocalEval::UnsafeOrNotFirst => {
                            return UncondLocalEval::UnsafeOrNotFirst;
                        }
                    }
                }
                UncondLocalEval::SafeTotalNoTarget
            }
            HirExpr::BinOp { op, lhs, rhs, .. } => {
                if is_action_call && *op == BinOp::Eq && extract_compile_var(lhs).is_some() {
                    *needs_complete_cur = true;
                    if self.expr_evals_local_unconditionally_first(
                        rhs,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    ) == UncondLocalEval::EvaluatedTargetFirst
                    {
                        return UncondLocalEval::EvaluatedTargetFirst;
                    }
                    return UncondLocalEval::UnsafeOrNotFirst;
                }
                match self.expr_evals_local_unconditionally_first(
                    lhs,
                    target,
                    safe_locals,
                    let_defs,
                    visited,
                    is_action_call,
                    guard_ops,
                    needs_complete_cur,
                ) {
                    UncondLocalEval::EvaluatedTargetFirst => UncondLocalEval::EvaluatedTargetFirst,
                    UncondLocalEval::SafeTotalNoTarget => {
                        if self.expr_evals_local_unconditionally_first(
                            rhs,
                            target,
                            safe_locals,
                            let_defs,
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ) == UncondLocalEval::EvaluatedTargetFirst
                        {
                            UncondLocalEval::EvaluatedTargetFirst
                        } else {
                            UncondLocalEval::UnsafeOrNotFirst
                        }
                    }
                    UncondLocalEval::UnsafeOrNotFirst => UncondLocalEval::UnsafeOrNotFirst,
                }
            }
            HirExpr::Builtin { args, .. } => {
                args.first()
                    .map_or(UncondLocalEval::UnsafeOrNotFirst, |a0| {
                        if self.expr_evals_local_unconditionally_first(
                            a0,
                            target,
                            safe_locals,
                            let_defs,
                            visited,
                            is_action_call,
                            guard_ops,
                            needs_complete_cur,
                        ) == UncondLocalEval::EvaluatedTargetFirst
                        {
                            UncondLocalEval::EvaluatedTargetFirst
                        } else {
                            UncondLocalEval::UnsafeOrNotFirst
                        }
                    })
            }
            HirExpr::Let { defs, body, .. } => {
                if defs.iter().any(|d| d.local == target) {
                    UncondLocalEval::UnsafeOrNotFirst
                } else {
                    let mut next_defs: Vec<(LocalId, Option<&'a HirExpr>)> =
                        Vec::with_capacity(let_defs.len() + defs.len());
                    next_defs.extend_from_slice(let_defs);
                    for d in defs {
                        next_defs.push((
                            d.local,
                            if d.params.is_empty() {
                                Some(&d.body)
                            } else {
                                None
                            },
                        ));
                    }
                    self.expr_evals_local_unconditionally_first(
                        body,
                        target,
                        safe_locals,
                        &next_defs,
                        visited,
                        is_action_call,
                        guard_ops,
                        needs_complete_cur,
                    )
                }
            }
            HirExpr::OpCall { op, args, .. } => {
                let inner_def = self.spec.op(*op);
                if args.len() != inner_def.params.len()
                    || !inner_def.params.iter().all(|p| p.arity == 0)
                {
                    return UncondLocalEval::UnsafeOrNotFirst;
                }
                let mut inner_safe = HashSet::new();
                let mut safe_args_needs_cur = false;
                let mut target_candidates: Vec<(usize, Vec<OpId>, bool)> = Vec::new();
                for (j, a) in args.iter().enumerate() {
                    let mut arg_guards = Vec::new();
                    let mut arg_needs_cur = false;
                    match self.expr_evals_local_unconditionally_first(
                        a,
                        target,
                        safe_locals,
                        let_defs,
                        visited,
                        is_action_call,
                        &mut arg_guards,
                        &mut arg_needs_cur,
                    ) {
                        UncondLocalEval::EvaluatedTargetFirst => {
                            target_candidates.push((j, arg_guards, arg_needs_cur));
                        }
                        UncondLocalEval::SafeTotalNoTarget => {
                            safe_args_needs_cur |= arg_needs_cur;
                            inner_safe.insert(inner_def.params[j].local);
                        }
                        UncondLocalEval::UnsafeOrNotFirst => {}
                    }
                }
                for (j, arg_guards, arg_needs_cur) in target_candidates {
                    let mut call_guards = Vec::new();
                    let mut call_needs_cur = false;
                    if self.op_param_is_unconditional_first(
                        *op,
                        j,
                        &inner_safe,
                        visited,
                        is_action_call,
                        &mut call_guards,
                        &mut call_needs_cur,
                    ) {
                        *needs_complete_cur |=
                            safe_args_needs_cur || arg_needs_cur || call_needs_cur;
                        Self::merge_guard_ops(guard_ops, &arg_guards);
                        Self::merge_guard_ops(guard_ops, &call_guards);
                        return UncondLocalEval::EvaluatedTargetFirst;
                    }
                }
                UncondLocalEval::UnsafeOrNotFirst
            }
            _ => UncondLocalEval::UnsafeOrNotFirst,
        }
    }

    fn memo_cond_for_mode(
        mode: EvalMode,
        memo_guard_in_pure: &str,
        memo_guard_in_act: &str,
        memo_flag: Option<&str>,
    ) -> String {
        let base = match mode {
            EvalMode::Pure { in_prime, .. } => {
                if memo_guard_in_pure == "false" || in_prime == "true" {
                    "false".to_owned()
                } else if memo_guard_in_pure == "true" && in_prime == "false" {
                    "true".to_owned()
                } else if in_prime == "false" {
                    memo_guard_in_pure.to_owned()
                } else if memo_guard_in_pure == "true" {
                    format!("!{in_prime}")
                } else {
                    format!("!{in_prime} && {memo_guard_in_pure}")
                }
            }
            EvalMode::Action { in_prime: true } => "false".to_owned(),
            EvalMode::Action { in_prime: false } => memo_guard_in_act.to_owned(),
        };
        match memo_flag {
            Some(flag) if base != "false" => {
                if base == "true" {
                    flag.to_owned()
                } else {
                    format!("{base} && {flag}")
                }
            }
            _ => base,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_lazy_dargs_call_inputs(
        &mut self,
        args: &'a [HirExpr],
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> Vec<String> {
        let mut dargs = Vec::with_capacity(args.len());
        let ip_expr = Self::mode_in_prime_expr(mode);
        for a in args {
            if let HirExpr::OpRef { op, .. } = a {
                dargs.push(format!(
                    "FastDynLocal::Call(FastDynCall::Op(ctx.resolve_op(OpId({}))))",
                    op.0
                ));
                continue;
            }
            if let HirExpr::Lambda { .. } = a {
                let ptr = std::ptr::from_ref::<HirExpr>(a) as usize;
                let cid = self.closure_by_ptr.get(&ptr).copied().unwrap_or(0);
                self.mark_closure_used(cid);
                let cslice = self.emit_closure_capture_slice(cid, env, mode, indent);
                dargs.push(format!(
                    "FastDynLocal::Call(FastDynCall::FastClosure {{ id: {cid}, captured: {cslice} }})"
                ));
                continue;
            }
            if let HirExpr::LocalVar { local, span } = a {
                match env.bindings.get(local).cloned() {
                    Some(LocalVarRepr::LazyHelper {
                        cell,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag,
                        thunk_cid,
                        is_pure_total,
                        ..
                    }) => {
                        if is_pure_total {
                            let av = self.emit_read_local(
                                *local, *span, env, mode, cache_expr, depth_expr, indent,
                            );
                            dargs.push(format!("FastDynLocal::Val({av})"));
                        } else {
                            self.mark_closure_used(thunk_cid);
                            let cslice =
                                self.emit_lazy_helper_capture_slice(*local, env, mode, indent);
                            let memo_expr = Self::lazy_helper_thunk_memo_expr(
                                mode,
                                &cell,
                                &memo_guard_in_pure,
                                &memo_guard_in_act,
                                memo_flag.as_deref(),
                            );
                            dargs.push(format!(
                                "FastDynLocal::FastThunk {{ id: {thunk_cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}"
                            ));
                        }
                        continue;
                    }
                    Some(LocalVarRepr::FastValExpr(fv_expr)) => {
                        dargs.push(format!(
                            "match {fv_expr} {{ FastVal::Val(_v) => FastDynLocal::Val(_v), FastVal::Thunk {{ id: _tid, captured: _tcap, memo: _tm, in_prime: _tip }} => FastDynLocal::FastThunk {{ id: _tid, captured: _tcap, memo: _tm, in_prime: _tip }}, FastVal::Callable(FastCallable::Op(_op)) => FastDynLocal::Call(FastDynCall::Op(_op)), FastVal::Callable(FastCallable::Closure {{ id: _cid, captured: _ccap }}) => FastDynLocal::Call(FastDynCall::FastClosure {{ id: _cid, captured: _ccap }}) }}"
                        ));
                        continue;
                    }
                    _ => {}
                }
            }
            let ptr = std::ptr::from_ref::<HirExpr>(a) as usize;
            if !Self::arg_is_pure_total(a, env)
                && let Some(&cid) = self.closure_by_ptr.get(&ptr)
            {
                self.mark_closure_used(cid);
                let cslice = self.emit_closure_capture_slice(cid, env, mode, indent);
                let can_memo = self.arg_memo_guard_for_mode(a, env, mode);
                let memo_expr = if can_memo == "false" {
                    "None".to_owned()
                } else if can_memo == "true" {
                    "Some(bump.alloc_cell(None))".to_owned()
                } else {
                    format!("if {can_memo} {{ Some(bump.alloc_cell(None)) }} else {{ None }}")
                };
                dargs.push(format!(
                    "FastDynLocal::FastThunk {{ id: {cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}"
                ));
            } else {
                let av = self.emit_aval_expr(a, env, mode, cache_expr, depth_expr, indent);
                dargs.push(format!("FastDynLocal::Val({av})"));
            }
        }
        dargs
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_local_call_aval(
        &mut self,
        local: LocalId,
        args: &'a [HirExpr],
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let arg_vars =
            self.emit_bound_fast_args(args, env, mode, cache_expr, depth_expr, indent, "_lva");
        let Some(LocalVarRepr::FastValExpr(target_expr)) = env.bindings.get(&local).cloned() else {
            let t = self.fresh_tmp("_lce");
            let _ = writeln!(
                self.out,
                "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_type_err({}, \"Local call target is not an operator\"));",
                span_expr(span)
            );
            return t;
        };
        let (sv_expr, ip_expr, ce, d_expr) =
            self.emit_split_sv_cache(mode, cache_expr, depth_expr, indent);
        let sp = span_expr(span);
        let t = self.fresh_tmp("_lc");
        let _ = writeln!(
            self.out,
            "{indent}let {t} = match {target_expr} {{\n\
             {indent}    FastVal::Callable(_cb) => eval.invoke_callable_fast(ctx, bump, {ce}, _cb, &[{}], {sv_expr}, {ip_expr}, {sp}, {d_expr})?,\n\
             {indent}    _ => return Err(fast_type_err({sp}, \"Local call target is not an operator\")),\n\
             {indent}}};",
            arg_vars.join(", ")
        );
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bound_fast_args(
        &mut self,
        args: &'a [HirExpr],
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
        prefix: &str,
    ) -> Vec<String> {
        let mut arg_vars = Vec::with_capacity(args.len());
        for a in args {
            let fv = self.emit_arg_expr(a, env, mode, cache_expr, depth_expr, indent);
            let av_t = self.fresh_tmp(prefix);
            let _ = writeln!(self.out, "{indent}let {av_t} = {fv};");
            arg_vars.push(av_t);
        }
        arg_vars
    }

    fn emit_arg_expr(
        &mut self,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        match expr {
            HirExpr::OpRef { op, .. } => {
                format!(
                    "FastVal::Callable(FastCallable::Op(ctx.resolve_op(OpId({}))))",
                    op.0
                )
            }
            HirExpr::Lambda { .. } => {
                let ptr = std::ptr::from_ref::<HirExpr>(expr) as usize;
                let cid = self.closure_by_ptr.get(&ptr).copied().unwrap_or(0);
                self.mark_closure_used(cid);
                let slice = self.emit_closure_capture_slice(cid, env, mode, indent);
                format!(
                    "FastVal::Callable(FastCallable::Closure {{ id: {cid}, captured: {slice} }})"
                )
            }
            HirExpr::LocalVar { local, span } => match env.bindings.get(local).cloned() {
                Some(LocalVarRepr::FastValExpr(s)) => s,
                Some(LocalVarRepr::LazyHelper {
                    cell,
                    memo_guard_in_pure,
                    memo_guard_in_act,
                    memo_flag,
                    is_pure_total: false,
                    thunk_cid,
                    ..
                }) => {
                    self.mark_closure_used(thunk_cid);
                    let cslice = self.emit_lazy_helper_capture_slice(*local, env, mode, indent);
                    let memo_expr = Self::lazy_helper_thunk_memo_expr(
                        mode,
                        &cell,
                        &memo_guard_in_pure,
                        &memo_guard_in_act,
                        memo_flag.as_deref(),
                    );
                    let ip_expr = Self::mode_in_prime_expr(mode);
                    format!(
                        "FastVal::Thunk {{ id: {thunk_cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}"
                    )
                }
                _ => {
                    let av = self
                        .emit_read_local(*local, *span, env, mode, cache_expr, depth_expr, indent);
                    format!("FastVal::Val({av})")
                }
            },
            _ => {
                let ptr = std::ptr::from_ref::<HirExpr>(expr) as usize;
                if !Self::arg_is_pure_total(expr, env)
                    && let Some(&cid) = self.closure_by_ptr.get(&ptr)
                {
                    self.mark_closure_used(cid);
                    let cslice = self.emit_closure_capture_slice(cid, env, mode, indent);
                    let ip_expr = Self::mode_in_prime_expr(mode);
                    let can_memo = self.arg_memo_guard_for_mode(expr, env, mode);
                    let memo_expr = if can_memo == "false" {
                        "None".to_owned()
                    } else if can_memo == "true" {
                        "Some(bump.alloc_cell(None))".to_owned()
                    } else {
                        format!("if {can_memo} {{ Some(bump.alloc_cell(None)) }} else {{ None }}")
                    };
                    format!(
                        "FastVal::Thunk {{ id: {cid}, captured: {cslice}, memo: {memo_expr}, in_prime: {ip_expr} }}"
                    )
                } else {
                    let av = self.emit_aval_expr(expr, env, mode, cache_expr, depth_expr, indent);
                    format!("FastVal::Val({av})")
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_binop_aval(
        &mut self,
        op: BinOp,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        match op {
            BinOp::Eq
            | BinOp::Neq
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::In
            | BinOp::NotIn
            | BinOp::Subseteq => {
                let b = self.emit_bool_binop(
                    op, lhs, rhs, span, env, mode, cache_expr, depth_expr, indent,
                );
                format!("eistla_ir::AVal::bool_val({b})")
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow => {
                let n = self.emit_int_binop(
                    op, lhs, rhs, span, env, mode, cache_expr, depth_expr, indent,
                );
                format!("eistla_ir::AVal::int({n})")
            }
            BinOp::Range => {
                let lo = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let hi = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_rng");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_int_range({lo}, {hi}, bump);"
                );
                t
            }
            BinOp::Union => {
                if let HirExpr::SetEnum(items, _) = rhs
                    && items.len() == 1
                {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let e =
                        self.emit_aval_expr(&items[0], env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_unis");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {l}.union_singleton({e}, ctx.shapes(), bump, {sp})?;"
                    );
                    return t;
                }
                if let HirExpr::SetEnum(items, _) = lhs
                    && items.len() == 1
                {
                    let e =
                        self.emit_aval_expr(&items[0], env, mode, cache_expr, depth_expr, indent);
                    let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_unis");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {r}.union_singleton({e}, ctx.shapes(), bump, {sp})?;"
                    );
                    return t;
                }
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_uni");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.union({r}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            BinOp::Intersect => {
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_cap");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.intersect({r}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            BinOp::SetDiff => {
                if let (HirExpr::Domain(lf, l_sp), HirExpr::Domain(rf, r_sp)) = (lhs, rhs) {
                    let sp1 = span_expr(*l_sp);
                    let sp2 = span_expr(*r_sp);
                    let f1 = self.emit_aval_expr(lf, env, mode, cache_expr, depth_expr, indent);
                    let _ = writeln!(self.out, "{indent}{f1}.ensure_is_func({sp1})?;");
                    let f2 = self.emit_aval_expr(rf, env, mode, cache_expr, depth_expr, indent);
                    let _ = writeln!(self.out, "{indent}{f2}.ensure_is_func({sp2})?;");
                    let t = self.fresh_tmp("_ddiff");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if {f1}.bitwise_eq({f2}) {{ eistla_ir::AVal::empty_set() }} else {{ {f1}.domain(ctx.shapes(), bump, {sp1})?.set_diff({f2}.domain(ctx.shapes(), bump, {sp2})?, ctx.shapes(), bump, {sp})? }};"
                    );
                    return t;
                }
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_diff");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.set_diff({r}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            BinOp::Concat => {
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_cat");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.seq_concat({r}, bump, {sp})?;"
                );
                t
            }
            BinOp::MapTo => {
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_mt");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_func(&[({l}, {r})], ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            BinOp::FuncCombine => {
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_fc");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.func_combine({r}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_bool_expr(
        &mut self,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let ptr = std::ptr::from_ref::<HirExpr>(expr) as usize;
        if env.hoists.contains_key(&ptr) {
            let hv = self.emit_aval_expr(expr, env, mode, cache_expr, depth_expr, indent);
            let sp = span_expr(expr.span().unwrap_or_default());
            let tb = self.fresh_tmp("_hb");
            let _ = writeln!(self.out, "{indent}let {tb} = {hv}.as_bool({sp})?;");
            return tb;
        }
        match expr {
            HirExpr::Bool(b) => b.to_string(),
            HirExpr::Not(inner, _) => {
                let b = self.emit_bool_expr(inner, env, mode, cache_expr, depth_expr, indent);
                format!("(!{b})")
            }
            HirExpr::And(items, _) => {
                if items.is_empty() {
                    return "true".to_owned();
                }
                let t = self.fresh_tmp("_and");
                let lbl = self.fresh_lbl("and");
                let saved = env.clone();
                let inner_indent = format!("{indent}    ");
                let _ = writeln!(self.out, "{indent}let {t}: bool = {lbl}: {{");
                for it in items {
                    if let HirExpr::BinOp {
                        op: BinOp::In,
                        lhs,
                        rhs,
                        ..
                    } = it
                        && let HirExpr::LocalVar { local: k_lid, .. } = lhs.as_ref()
                        && let HirExpr::Domain(f_expr, f_span) = rhs.as_ref()
                        && let Some(scope) = eval_mode_prime_scope(mode)
                        && let Some(fkey) = self.extract_func_key(f_expr)
                        && !env.func_entry_vals.contains_key(&(fkey, scope, *k_lid))
                    {
                        let k_v = self.emit_aval_expr(
                            lhs,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let f_v = self.emit_aval_expr(
                            f_expr,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let fv = self.fresh_tmp("_fv");
                        let fsp = span_expr(*f_span);
                        let _ = writeln!(
                            self.out,
                            "{inner_indent}let Some({fv}) = {f_v}.get_opt({k_v}, ctx.shapes(), {fsp})? else {{ break {lbl} false; }};"
                        );
                        env.bind_func_entry_val(fkey, scope, *k_lid, fv);
                        continue;
                    }
                    let b =
                        self.emit_bool_expr(it, env, mode, cache_expr, depth_expr, &inner_indent);
                    let _ = writeln!(self.out, "{inner_indent}if !{b} {{ break {lbl} false; }}");
                }
                *env = saved;
                let _ = writeln!(self.out, "{indent}    true");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Or(items, _) => {
                if items.is_empty() {
                    return "false".to_owned();
                }
                let t = self.fresh_tmp("_or");
                let lbl = self.fresh_lbl("or");
                let saved = env.clone();
                let inner_indent = format!("{indent}    ");
                let _ = writeln!(self.out, "{indent}let {t}: bool = {lbl}: {{");
                for it in items {
                    let not_in_pair = match it {
                        HirExpr::BinOp {
                            op: BinOp::NotIn,
                            lhs,
                            rhs,
                            ..
                        } => Some((lhs.as_ref(), rhs.as_ref())),
                        HirExpr::Not(inner, _) => match inner.as_ref() {
                            HirExpr::BinOp {
                                op: BinOp::In,
                                lhs,
                                rhs,
                                ..
                            } => Some((lhs.as_ref(), rhs.as_ref())),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((lhs, rhs)) = not_in_pair
                        && let HirExpr::LocalVar { local: k_lid, .. } = lhs
                        && let HirExpr::Domain(f_expr, f_span) = rhs
                        && let Some(scope) = eval_mode_prime_scope(mode)
                        && let Some(fkey) = self.extract_func_key(f_expr)
                        && !env.func_entry_vals.contains_key(&(fkey, scope, *k_lid))
                    {
                        let k_v = self.emit_aval_expr(
                            lhs,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let f_v = self.emit_aval_expr(
                            f_expr,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let fv = self.fresh_tmp("_fv");
                        let fsp = span_expr(*f_span);
                        let _ = writeln!(
                            self.out,
                            "{inner_indent}let Some({fv}) = {f_v}.get_opt({k_v}, ctx.shapes(), {fsp})? else {{ break {lbl} true; }};"
                        );
                        env.bind_func_entry_val(fkey, scope, *k_lid, fv);
                        continue;
                    }
                    let b =
                        self.emit_bool_expr(it, env, mode, cache_expr, depth_expr, &inner_indent);
                    let _ = writeln!(self.out, "{inner_indent}if {b} {{ break {lbl} true; }}");
                }
                *env = saved;
                let _ = writeln!(self.out, "{indent}    false");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Implies(lhs, rhs, _) => {
                let l = self.emit_bool_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_imp");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: bool = if !{l} {{ true }} else {{"
                );
                let r = self.emit_bool_expr(
                    rhs,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {r}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Iff(lhs, rhs, _) => {
                let l = self.emit_bool_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_bool_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_iff");
                let _ = writeln!(self.out, "{indent}let {t}: bool = {l} == {r};");
                t
            }
            HirExpr::BinOp {
                op:
                    op @ (BinOp::Eq
                    | BinOp::Neq
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::In
                    | BinOp::NotIn
                    | BinOp::Subseteq),
                lhs,
                rhs,
                span,
            } => self.emit_bool_binop(
                *op, lhs, rhs, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::Forall {
                binders,
                body,
                span,
            } => self.emit_quant_bool(
                true, binders, body, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::Exists {
                binders,
                body,
                span,
            } => self.emit_quant_bool(
                false, binders, body, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                if let Some((positive, k_lid, k_expr, f_expr, f_span)) =
                    match_in_domain_local_cond(cond)
                    && let Some(scope) = eval_mode_prime_scope(mode)
                    && let Some(fkey) = self.extract_func_key(f_expr)
                    && !env.func_entry_vals.contains_key(&(fkey, scope, k_lid))
                {
                    let k_v =
                        self.emit_aval_expr(k_expr, env, mode, cache_expr, depth_expr, indent);
                    let f_v =
                        self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
                    let fv = self.fresh_tmp("_fv");
                    let t = self.fresh_tmp("_bif");
                    let fsp = span_expr(f_span);
                    let saved = env.clone();
                    let inner_indent = format!("{indent}    ");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t}: bool = if let Some({fv}) = {f_v}.get_opt({k_v}, ctx.shapes(), {fsp})? {{"
                    );
                    if positive {
                        env.bind_func_entry_val(fkey, scope, k_lid, fv);
                        let tv = self.emit_bool_expr(
                            then_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{tv}");
                        *env = saved;
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let ev = self.emit_bool_expr(
                            else_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{ev}");
                    } else {
                        env.bind_func_entry_val(fkey, scope, k_lid, fv);
                        let ev = self.emit_bool_expr(
                            else_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{ev}");
                        *env = saved;
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let tv = self.emit_bool_expr(
                            then_br,
                            env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(self.out, "{inner_indent}{tv}");
                    }
                    let _ = writeln!(self.out, "{indent}}};");
                    return t;
                }
                let c = self.emit_bool_expr(cond, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_bif");
                let _ = writeln!(self.out, "{indent}let {t}: bool = if {c} {{");
                let tv = self.emit_bool_expr(
                    then_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {tv}");
                let _ = writeln!(self.out, "{indent}}} else {{");
                let ev = self.emit_bool_expr(
                    else_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {ev}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            HirExpr::Let { defs, body, .. } => {
                let t = self.fresh_tmp("_blet");
                let _ = writeln!(self.out, "{indent}let {t}: bool = {{");
                let saved = env.clone();
                let inner_indent = format!("{indent}    ");
                self.setup_let_defs(defs, env, mode, &inner_indent);
                let bv =
                    self.emit_bool_expr(body, env, mode, cache_expr, depth_expr, &inner_indent);
                *env = saved;
                let _ = writeln!(self.out, "{inner_indent}{bv}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            _ => {
                let v = self.emit_aval_expr(expr, env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(expr.span().unwrap_or_default());
                let t = self.fresh_tmp("_b");
                let _ = writeln!(self.out, "{indent}let {t} = {v}.as_bool({sp})?;");
                t
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_bool_binop(
        &mut self,
        op: BinOp,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        match op {
            BinOp::Eq | BinOp::Neq => {
                let neg = if op == BinOp::Neq { "!" } else { "" };
                if let HirExpr::Int(k) = rhs {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_eqi");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {neg}({l}.eq_scalar(eistla_ir::AVal::int({}), ctx.shapes(), {sp})?);",
                        i64_lit_expr(*k)
                    );
                    return t;
                }
                if let HirExpr::Bool(b) = rhs {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_eqb");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {neg}({l}.eq_scalar(eistla_ir::AVal::bool_val({b}), ctx.shapes(), {sp})?);"
                    );
                    return t;
                }
                if let HirExpr::Str(s) = rhs {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_eqs");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {neg}({l}.eq_scalar(eistla_ir::AVal::str_id(StrId({})), ctx.shapes(), {sp})?);",
                        s.0
                    );
                    return t;
                }
                if let Some((vars_list, guard_ops)) =
                    extract_var_tuple_pair(self.spec, &self.op_static_side_effect, lhs, rhs)
                {
                    let guard_prefix = if guard_ops.is_empty() {
                        String::new()
                    } else {
                        let checks = guard_ops
                            .iter()
                            .map(|g| format!("ctx.resolve_op(OpId({0})) == OpId({0})", g.0))
                            .collect::<Vec<_>>()
                            .join(" && ");
                        format!("{checks} && ")
                    };
                    let var_indices = vars_list
                        .iter()
                        .map(|v| format!("{}usize", v.0))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let cmp_res = if op == BinOp::Eq { "_all" } else { "!_all" };
                    let fast_cond = match mode {
                        EvalMode::Action { in_prime: false } if self.spec.vars.len() <= 128 => {
                            let vars_mask = vars_list.iter().fold(0u128, |m, v| m | (1u128 << v.0));
                            Some((
                                true,
                                format!(
                                    "!solver.is_init && {guard_prefix}(solver.bound_mask & {vars_mask}u128) == {vars_mask}u128"
                                ),
                            ))
                        }
                        EvalMode::Pure { sv, in_prime } if in_prime != "true" => {
                            let prime_prefix = if in_prime == "false" {
                                String::new()
                            } else {
                                format!("!{in_prime} && ")
                            };
                            Some((
                                false,
                                format!(
                                    "{prime_prefix}{guard_prefix}let Some(_all) = {sv}.eq_vars_direct(ctx.shapes(), &[{var_indices}])"
                                ),
                            ))
                        }
                        _ => None,
                    };
                    if let Some((is_action_loop, cond_expr)) = fast_cond {
                        let t = self.fresh_tmp("_eqv");
                        let inner_indent = format!("{indent}    ");
                        let _ = writeln!(self.out, "{indent}let {t} = if {cond_expr} {{");
                        if is_action_loop {
                            let _ = writeln!(self.out, "{inner_indent}let mut _all = true;");
                            let _ =
                                writeln!(self.out, "{inner_indent}for &_vi in &[{var_indices}] {{");
                            let _ = writeln!(
                                self.out,
                                "{inner_indent}    if !solver.unprimed[_vi].eq_val(solver.partial[_vi], ctx.shapes()) {{ _all = false; break; }}"
                            );
                            let _ = writeln!(self.out, "{inner_indent}}}");
                        }
                        let _ = writeln!(self.out, "{inner_indent}{cmp_res}");
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        let mut fallback_env = env.clone();
                        let l = self.emit_aval_expr(
                            lhs,
                            &mut fallback_env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let r = self.emit_aval_expr(
                            rhs,
                            &mut fallback_env,
                            mode,
                            cache_expr,
                            depth_expr,
                            &inner_indent,
                        );
                        let _ = writeln!(
                            self.out,
                            "{inner_indent}{neg}({l}.tla_eq({r}, ctx.shapes(), {sp})?)"
                        );
                        let _ = writeln!(self.out, "{indent}}};");
                        return t;
                    }
                }
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_eq");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {neg}({l}.tla_eq({r}, ctx.shapes(), {sp})?);"
                );
                t
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let a = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let b = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let cmp = match op {
                    BinOp::Lt => "<",
                    BinOp::Le => "<=",
                    BinOp::Gt => ">",
                    BinOp::Ge => ">=",
                    _ => unreachable!(),
                };
                let t = self.fresh_tmp("_cmp");
                let _ = writeln!(self.out, "{indent}let {t} = {a} {cmp} {b};");
                t
            }
            BinOp::In | BinOp::NotIn => {
                let neg = if op == BinOp::NotIn { "!" } else { "" };
                if let Some(ssc) = try_const_small_set(rhs) {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let sp = span_expr(span);
                    let t = self.fresh_tmp("_inm");
                    match ssc {
                        SmallSetConst::IntMask(mask) => {
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = {neg}({l}.in_int_set_mask_checked({mask}u64, ctx.shapes(), {sp})?);"
                            );
                        }
                        SmallSetConst::StrMask(mask) => {
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = {neg}({l}.in_str_set_mask_checked({mask}u64, ctx.shapes(), {sp})?);"
                            );
                        }
                    }
                    return t;
                }
                match rhs {
                    HirExpr::Domain(f_expr, f_sp) => {
                        let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                        let f =
                            self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
                        let dsp = span_expr(*f_sp);
                        let t = self.fresh_tmp("_ind");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = {neg}({f}.domain_contains({l}, ctx.shapes(), {dsp})?);"
                        );
                        return t;
                    }
                    HirExpr::BuiltinSet(BuiltinSet::Nat) => {
                        let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                        let t = self.fresh_tmp("_innat");
                        let _ =
                            writeln!(self.out, "{indent}let {t} = {neg}({l}.in_nat_fast({sp})?);");
                        return t;
                    }
                    HirExpr::BuiltinSet(BuiltinSet::Int) => {
                        let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                        let t = self.fresh_tmp("_inint");
                        let _ =
                            writeln!(self.out, "{indent}let {t} = {neg}({l}.in_int_fast({sp})?);");
                        return t;
                    }
                    HirExpr::BuiltinSet(BuiltinSet::Str) => {
                        let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                        let t = self.fresh_tmp("_instr");
                        let _ =
                            writeln!(self.out, "{indent}let {t} = {neg}({l}.in_str_fast({sp})?);");
                        return t;
                    }
                    HirExpr::FuncSet {
                        domain, codomain, ..
                    } => {
                        let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                        let d =
                            self.emit_aval_expr(domain, env, mode, cache_expr, depth_expr, indent);
                        let c = self
                            .emit_aval_expr(codomain, env, mode, cache_expr, depth_expr, indent);
                        let t = self.fresh_tmp("_infs");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = {neg}({l}.in_func_set_fast({d}, {c}, ctx.shapes(), bump, {sp})?);"
                        );
                        return t;
                    }
                    HirExpr::RecordSet(fields, _) if !fields.is_empty() => {
                        let mut sorted_fids: Vec<StrId> = fields.iter().map(|(s, _)| *s).collect();
                        sorted_fids.sort_unstable();
                        let all_distinct = sorted_fids.windows(2).all(|w| w[0] != w[1]);
                        if all_distinct
                            && let Some(&sid) = self.analysis.shape_id_by_fields.get(&sorted_fids)
                        {
                            let l =
                                self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                            let mut evaled: Vec<(StrId, String)> = Vec::with_capacity(fields.len());
                            for (k, e) in fields {
                                evaled.push((
                                    *k,
                                    self.emit_aval_expr(
                                        e, env, mode, cache_expr, depth_expr, indent,
                                    ),
                                ));
                            }
                            evaled.sort_unstable_by_key(|(k, _)| *k);
                            let set_args: Vec<&str> =
                                evaled.iter().map(|(_, v)| v.as_str()).collect();
                            let t = self.fresh_tmp("_inrs");
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = {neg}({l}.in_record_set_shape(eistla_ir::aval::ShapeId({sid}), &[{}], ctx.shapes(), bump, {sp})?);",
                                set_args.join(", ")
                            );
                            return t;
                        }
                    }
                    _ => {}
                }
                if let HirExpr::BinOp {
                    op: BinOp::SetDiff | BinOp::Union | BinOp::Intersect,
                    ..
                } = rhs
                {
                    let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                    let hit = self.emit_set_contains_expr(
                        &l, rhs, span, env, mode, cache_expr, depth_expr, indent,
                    );
                    if op == BinOp::NotIn {
                        let t = self.fresh_tmp("_nin");
                        let _ = writeln!(self.out, "{indent}let {t} = !{hit};");
                        return t;
                    }
                    return hit;
                }
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_in");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {neg}({r}.contains_fast({l}, ctx.shapes(), bump, {sp})?);"
                );
                t
            }
            BinOp::Subseteq => {
                if let (HirExpr::Domain(f_expr, f_sp), HirExpr::Domain(g_expr, g_sp)) = (lhs, rhs) {
                    let f_v =
                        self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
                    let g_v =
                        self.emit_aval_expr(g_expr, env, mode, cache_expr, depth_expr, indent);
                    let t = self.fresh_tmp("_domsube");
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = {f_v}.is_domain_subset_of({g_v}, ctx.shapes(), {}, {})?;",
                        span_expr(*f_sp),
                        span_expr(*g_sp)
                    );
                    return t;
                }
                let l = self.emit_aval_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let r = self.emit_aval_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_sube");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {l}.is_subset_of({r}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            _ => unreachable!("non-bool binop passed to emit_bool_binop"),
        }
    }

    fn emit_int_expr(
        &mut self,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        match expr {
            HirExpr::Int(n) => i64_lit_expr(*n),
            HirExpr::UnaryOp {
                op: UnaryOp::Neg,
                expr: inner,
                span,
            } => {
                let v = self.emit_int_expr(inner, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_neg");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {v}.checked_neg().ok_or_else(|| fast_overflow_err({}, \"Integer overflow in unary negation\"))?;",
                    span_expr(*span)
                );
                t
            }
            HirExpr::BinOp {
                op:
                    op
                    @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow),
                lhs,
                rhs,
                span,
            } => self.emit_int_binop(
                *op, lhs, rhs, *span, env, mode, cache_expr, depth_expr, indent,
            ),
            HirExpr::Builtin {
                op: BuiltinOp::Len,
                args,
                span,
            } if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(*span);
                let t = self.fresh_tmp("_len");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = i64::try_from({v}.as_seq({sp})?.len()).map_err(|_| fast_overflow_err({sp}, \"Sequence length exceeds i64\"))?;"
                );
                t
            }
            HirExpr::Builtin {
                op: BuiltinOp::Cardinality,
                args,
                span,
            } if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(*span);
                let t = self.fresh_tmp("_card");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {v}.cardinality(ctx.shapes(), bump, {sp})?;"
                );
                t
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let c = self.emit_bool_expr(cond, env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_iif");
                let _ = writeln!(self.out, "{indent}let {t}: i64 = if {c} {{");
                let tv = self.emit_int_expr(
                    then_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {tv}");
                let _ = writeln!(self.out, "{indent}}} else {{");
                let ev = self.emit_int_expr(
                    else_br,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}    {ev}");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            _ => {
                let v = self.emit_aval_expr(expr, env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(expr.span().unwrap_or_default());
                let t = self.fresh_tmp("_i");
                let _ = writeln!(self.out, "{indent}let {t} = {v}.as_int({sp})?;");
                t
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_int_binop(
        &mut self,
        op: BinOp,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let a = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
        let b = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
        let sp = span_expr(span);
        let t = self.fresh_tmp("_iv");
        match op {
            BinOp::Add => {
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {a}.checked_add({b}).ok_or_else(|| fast_overflow_err({sp}, \"Integer overflow in addition\"))?;"
                );
            }
            BinOp::Sub => {
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {a}.checked_sub({b}).ok_or_else(|| fast_overflow_err({sp}, \"Integer overflow in subtraction\"))?;"
                );
            }
            BinOp::Mul => {
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {a}.checked_mul({b}).ok_or_else(|| fast_overflow_err({sp}, \"Integer overflow in multiplication\"))?;"
                );
            }
            BinOp::IntDiv => {
                let _ = writeln!(self.out, "{indent}let {t} = floor_div({a}, {b}, {sp})?;");
            }
            BinOp::Mod => {
                let _ = writeln!(self.out, "{indent}let {t} = tla_mod({a}, {b}, {sp})?;");
            }
            BinOp::Pow => {
                let _ = writeln!(self.out, "{indent}let {t} = fast_pow({a}, {b}, {sp})?;");
            }
            _ => unreachable!("non-int binop passed to emit_int_binop"),
        }
        t
    }

    // -----------------------------------------------------------------------
    // Quantifiers, CHOOSE, Sets, FuncCtor, Builtins
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_set_leaf_prep(
        &mut self,
        set_expr: &'a HirExpr,
        outer_span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> FastSetLeaf {
        if let Some(ssc) = try_const_small_set(set_expr) {
            return FastSetLeaf::Small(ssc);
        }
        match set_expr {
            HirExpr::Domain(f_expr, f_sp) => {
                let fv = self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
                let _ = writeln!(
                    self.out,
                    "{indent}{fv}.ensure_is_func({})?;",
                    span_expr(*f_sp)
                );
                FastSetLeaf::Domain(fv, *f_sp)
            }
            HirExpr::BuiltinSet(bs) => FastSetLeaf::Builtin(*bs),
            _ => {
                let sv = self.emit_aval_expr(set_expr, env, mode, cache_expr, depth_expr, indent);
                let sp = span_expr(set_expr.span().unwrap_or(outer_span));
                let _ = writeln!(self.out, "{indent}{sv}.ensure_is_set({sp})?;");
                FastSetLeaf::Plain(sv)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prep_set_contains_tree(
        &mut self,
        set_expr: &'a HirExpr,
        outer_span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> PreparedSetTree<'a> {
        if let HirExpr::BinOp {
            op: op @ (BinOp::SetDiff | BinOp::Union | BinOp::Intersect),
            lhs,
            rhs,
            ..
        } = set_expr
        {
            let l = Box::new(self.prep_set_contains_tree(
                lhs, outer_span, env, mode, cache_expr, depth_expr, indent,
            ));
            let r = Box::new(self.prep_set_contains_tree(
                rhs, outer_span, env, mode, cache_expr, depth_expr, indent,
            ));
            return PreparedSetTree::Bin {
                op: *op,
                lhs: l,
                rhs: r,
            };
        }
        let leaf = self.emit_set_leaf_prep(
            set_expr, outer_span, env, mode, cache_expr, depth_expr, indent,
        );
        PreparedSetTree::Leaf {
            expr: set_expr,
            leaf,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_leaf_contains(
        &mut self,
        needle: &str,
        set_expr: &'a HirExpr,
        leaf: &FastSetLeaf,
        outer_span: Span,
        indent: &str,
    ) -> String {
        let sp = span_expr(set_expr.span().unwrap_or(outer_span));
        match leaf {
            FastSetLeaf::Small(SmallSetConst::IntMask(mask)) => {
                let t = self.fresh_tmp("_inm");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {needle}.in_int_set_mask_checked({mask}u64, ctx.shapes(), {sp})?;"
                );
                t
            }
            FastSetLeaf::Small(SmallSetConst::StrMask(mask)) => {
                let t = self.fresh_tmp("_inm");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {needle}.in_str_set_mask_checked({mask}u64, ctx.shapes(), {sp})?;"
                );
                t
            }
            FastSetLeaf::Domain(f_v, f_sp) => {
                let t = self.fresh_tmp("_ind");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {f_v}.domain_contains({needle}, ctx.shapes(), {})?;",
                    span_expr(*f_sp)
                );
                t
            }
            FastSetLeaf::Builtin(BuiltinSet::Nat) => {
                let t = self.fresh_tmp("_innat");
                let _ = writeln!(self.out, "{indent}let {t} = {needle}.in_nat_fast({sp})?;");
                t
            }
            FastSetLeaf::Builtin(BuiltinSet::Int) => {
                let t = self.fresh_tmp("_inint");
                let _ = writeln!(self.out, "{indent}let {t} = {needle}.in_int_fast({sp})?;");
                t
            }
            FastSetLeaf::Builtin(BuiltinSet::Str) => {
                let t = self.fresh_tmp("_instr");
                let _ = writeln!(self.out, "{indent}let {t} = {needle}.in_str_fast({sp})?;");
                t
            }
            FastSetLeaf::Plain(s_v) => {
                let t = self.fresh_tmp("_in");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = {s_v}.contains_fast({needle}, ctx.shapes(), bump, {sp})?;"
                );
                t
            }
        }
    }

    fn emit_prepared_set_contains(
        &mut self,
        needle: &str,
        tree: &PreparedSetTree<'a>,
        outer_span: Span,
        indent: &str,
    ) -> String {
        match tree {
            PreparedSetTree::Leaf { expr, leaf } => {
                self.emit_set_leaf_contains(needle, expr, leaf, outer_span, indent)
            }
            PreparedSetTree::Bin {
                op: BinOp::Union,
                lhs,
                rhs,
            } => {
                let inner = format!("{indent}    ");
                let lhs_res = self.fresh_tmp("_ulhs");
                let _ = writeln!(
                    self.out,
                    "{indent}let {lhs_res}: EvalResult<bool> = (|| -> EvalResult<bool> {{"
                );
                let l_var = self.emit_prepared_set_contains(needle, lhs, outer_span, &inner);
                let _ = writeln!(self.out, "{inner}Ok({l_var})");
                let _ = writeln!(self.out, "{indent}}})();");
                let chk_rhs = self.fresh_tmp("_urhs");
                let _ = writeln!(
                    self.out,
                    "{indent}let {chk_rhs} = || -> EvalResult<bool> {{"
                );
                let r_var = self.emit_prepared_set_contains(needle, rhs, outer_span, &inner);
                let _ = writeln!(self.out, "{inner}Ok({r_var})");
                let _ = writeln!(self.out, "{indent}}};");
                let t = self.fresh_tmp("_setin");
                let _ = writeln!(self.out, "{indent}let {t} = match {lhs_res} {{");
                let _ = writeln!(self.out, "{inner}Ok(true) => true,");
                let _ = writeln!(self.out, "{inner}Ok(false) => {chk_rhs}()?,");
                let _ = writeln!(self.out, "{inner}Err(_ea) => match {chk_rhs}() {{");
                let _ = writeln!(self.out, "{inner}    Ok(true) => true,");
                let _ = writeln!(self.out, "{inner}    _ => return Err(_ea),");
                let _ = writeln!(self.out, "{inner}}},");
                let _ = writeln!(self.out, "{indent}}};");
                t
            }
            PreparedSetTree::Bin { op, lhs, rhs } => {
                let inner = format!("{indent}    ");
                let l_var = self.emit_prepared_set_contains(needle, lhs, outer_span, indent);
                let t = self.fresh_tmp("_setin");
                let _ = writeln!(self.out, "{indent}let {t} = if {l_var} {{");
                let r_var = self.emit_prepared_set_contains(needle, rhs, outer_span, &inner);
                if *op == BinOp::SetDiff {
                    let _ = writeln!(self.out, "{inner}!{r_var}");
                } else {
                    let _ = writeln!(self.out, "{inner}{r_var}");
                }
                let _ = writeln!(self.out, "{indent}}} else {{ false }};");
                t
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_contains_expr(
        &mut self,
        needle: &str,
        set_expr: &'a HirExpr,
        outer_span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let tree = self.prep_set_contains_tree(
            set_expr, outer_span, env, mode, cache_expr, depth_expr, indent,
        );
        self.emit_prepared_set_contains(needle, &tree, outer_span, indent)
    }

    fn prepare_licm_hoists(
        &mut self,
        body: &'a HirExpr,
        binders: &'a [Binder],
        env: &mut LocalEnv,
        indent: &str,
    ) {
        let mut loop_locals: HashSet<LocalId> = HashSet::new();
        for b in binders {
            push_pattern_local_set(&b.pattern, &mut loop_locals);
        }
        for h in find_licm_hoists(body, &loop_locals) {
            let mut guard_ops = Vec::new();
            let mut visited = HashSet::new();
            if !self.collect_licm_guard_ops(h, &mut guard_ops, &mut visited) {
                continue;
            }
            guard_ops.sort_unstable_by_key(|id| id.0);
            guard_ops.dedup();
            let ptr = std::ptr::from_ref::<HirExpr>(h) as usize;
            if env.hoists.contains_key(&ptr) {
                continue;
            }
            let hcell = self.fresh_tmp("_hoist");
            let _ = writeln!(
                self.out,
                "{indent}let mut {hcell}: Option<eistla_ir::AVal<'a>> = None;"
            );
            env.hoists.insert(ptr, (hcell, guard_ops));
        }
    }

    fn collect_licm_guard_ops(
        &self,
        expr: &HirExpr,
        guard_ops: &mut Vec<OpId>,
        visited: &mut HashSet<OpId>,
    ) -> bool {
        if matches!(
            expr,
            HirExpr::Prime(_, _)
                | HirExpr::Unchanged(_, _)
                | HirExpr::Enabled(_, _)
                | HirExpr::LocalCall { .. }
                | HirExpr::OpRef { .. }
                | HirExpr::Lambda { .. }
                | HirExpr::Always(_, _)
                | HirExpr::Eventually(_, _)
                | HirExpr::LeadsTo(_, _, _)
                | HirExpr::BoxAction { .. }
                | HirExpr::WeakFairness { .. }
                | HirExpr::StrongFairness { .. }
                | HirExpr::Builtin {
                    op: BuiltinOp::Print
                        | BuiltinOp::PrintT
                        | BuiltinOp::Assert
                        | BuiltinOp::RandomElement,
                    ..
                }
        ) {
            return false;
        }
        if let HirExpr::OpCall { op, .. } | HirExpr::Const { op, .. } = expr {
            let idx = usize::from(op.0);
            let def = self.spec.op(*op);
            if def.level > OpLevel::State || self.op_static_side_effect[idx] {
                return false;
            }
            if def.overridable {
                guard_ops.push(*op);
            }
            if visited.insert(*op)
                && let OpBody::Expr(body) = &def.body
                && !self.collect_licm_guard_ops(body, guard_ops, visited)
            {
                return false;
            }
        }
        let mut ok = true;
        visit_expr_children(expr, &mut |c| {
            if ok && !self.collect_licm_guard_ops(c, guard_ops, visited) {
                ok = false;
            }
        });
        ok
    }

    fn emit_pattern_bind_local(
        &mut self,
        pat: &BinderPattern,
        elem_var: &str,
        span: Span,
        env: &mut LocalEnv,
        indent: &str,
    ) {
        match pat {
            BinderPattern::Single(id) => {
                env.bind_aval(*id, elem_var.to_owned());
            }
            BinderPattern::Tuple(ids) => {
                let seq = self.fresh_tmp("_tup_b");
                let sp = span_expr(span);
                let _ = writeln!(self.out, "{indent}let {seq} = {elem_var}.as_seq({sp})?;");
                let _ = writeln!(
                    self.out,
                    "{indent}if {seq}.len() != {} {{ return Err(fast_type_err({sp}, \"Tuple pattern length mismatch\")); }}",
                    ids.len()
                );
                for (i, &id) in ids.iter().enumerate() {
                    env.bind_aval(id, format!("{seq}[{i}]"));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_quant_bool(
        &mut self,
        is_forall: bool,
        binders: &'a [Binder],
        body: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        if is_forall
            && binders.len() == 1
            && let BinderPattern::Single(b_local) = binders[0].pattern
            && let HirExpr::Domain(dom_inner, bsp) = binders[0].set.as_ref()
            && let HirExpr::Prime(var_inner, _) = dom_inner.as_ref()
            && let HirExpr::StateVar { var, span: vsp } = var_inner.as_ref()
            && let HirExpr::Implies(lhs, _, _) = body
            && forall_domain_prime_lhs_false_when_unchanged(lhs, b_local, *var)
        {
            let skip_supported = matches!(mode, EvalMode::Pure { .. })
                || matches!(mode, EvalMode::Action { in_prime: false } if self.spec.vars.len() <= 128);
            if skip_supported {
                let next_v =
                    self.emit_aval_expr(dom_inner, env, mode, cache_expr, depth_expr, indent);
                let _ = writeln!(
                    self.out,
                    "{indent}{next_v}.ensure_is_func({})?;",
                    span_expr(*bsp)
                );
                let cv = self.fresh_tmp("_fcv");
                match mode {
                    EvalMode::Pure { sv, .. } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {cv} = {sv}.has_complete_cur() && !{next_v}.has_lazy_set() && {next_v}.bitwise_eq({sv}.get_var_cur(&eval.spec, {}, {})?);",
                            var.0,
                            span_expr(*vsp)
                        );
                    }
                    EvalMode::Action { in_prime: false } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {cv} = !solver.is_init && !{next_v}.has_lazy_set() && {next_v}.bitwise_eq(solver.unprimed[{}]);",
                            var.0
                        );
                    }
                    EvalMode::Action { in_prime: true } => unreachable!(),
                }
                let saved = env.clone();
                self.prepare_licm_hoists(body, binders, env, indent);
                let res = self.fresh_tmp("_fa");
                let _ = writeln!(self.out, "{indent}let mut {res}: bool = true;");
                let _ = writeln!(self.out, "{indent}if !{cv} {{");
                let inner_i = format!("{indent}    ");
                self.emit_quant_nest(
                    binders, 0, true, body, span, &res, env, mode, cache_expr, depth_expr, &inner_i,
                );
                let _ = writeln!(self.out, "{indent}}}");
                *env = saved;
                return res;
            }
        }
        let saved = env.clone();
        self.prepare_licm_hoists(body, binders, env, indent);
        let res = self.fresh_tmp(if is_forall { "_fa" } else { "_ex" });
        let _ = writeln!(self.out, "{indent}let mut {res}: bool = {is_forall};");
        self.emit_quant_nest(
            binders, 0, is_forall, body, span, &res, env, mode, cache_expr, depth_expr, indent,
        );
        *env = saved;
        res
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_base_set_iter<F>(
        &mut self,
        set_expr: &'a HirExpr,
        b_span: Span,
        single_pattern: bool,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
        tail_ok: Option<&str>,
        emit_inner: F,
    ) where
        F: FnOnce(
            &mut Self,
            &mut LocalEnv,
            &str,
            bool,
            String,
            Option<(PureFuncKey, PrimeScope, String)>,
        ),
    {
        let bsp = span_expr(b_span);
        if single_pattern
            && let HirExpr::BinOp {
                op: BinOp::Range,
                lhs,
                rhs,
                ..
            } = set_expr
        {
            let lo = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
            let hi = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
            let nv = self.fresh_tmp("_mn");
            let ev = self.fresh_tmp("_me");
            let _ = writeln!(self.out, "{indent}for {nv} in {lo}..={hi} {{");
            let inner = format!("{indent}    ");
            let _ = writeln!(self.out, "{inner}let {ev} = eistla_ir::AVal::int({nv});");
            emit_inner(self, env, &inner, false, ev, None);
            let _ = writeln!(self.out, "{indent}}}");
            return;
        }
        if single_pattern && let HirExpr::Domain(f_expr, _) = set_expr {
            let f_v = self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
            let kv = self.fresh_tmp("_dk");
            let vv = self.fresh_tmp("_dv");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_entry(ctx.shapes(), {bsp}, |{kv}, {vv}| {{"
            );
            let inner = format!("{indent}    ");
            let dom_info = self
                .extract_func_key(f_expr)
                .zip(eval_mode_prime_scope(mode))
                .map(|(fk, sc)| (fk, sc, vv));
            emit_inner(self, env, &inner, true, kv, dom_info);
            if let Some(ok_expr) = tail_ok {
                let _ = writeln!(self.out, "{inner}Ok({ok_expr})");
            }
            let _ = writeln!(self.out, "{indent}}})?;");
            return;
        }
        if single_pattern
            && let HirExpr::BinOp {
                op: BinOp::Union,
                lhs,
                rhs,
                ..
            } = set_expr
            && let (HirExpr::Domain(f_expr, f_sp), HirExpr::Domain(g_expr, g_sp)) = (&**lhs, &**rhs)
        {
            let f_v = self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
            let g_v = self.emit_aval_expr(g_expr, env, mode, cache_expr, depth_expr, indent);
            let kv = self.fresh_tmp("_duk");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_domain_union_key({g_v}, ctx.shapes(), {}, {}, |{kv}| {{",
                span_expr(*f_sp),
                span_expr(*g_sp)
            );
            let inner = format!("{indent}    ");
            emit_inner(self, env, &inner, true, kv, None);
            if let Some(ok_expr) = tail_ok {
                let _ = writeln!(self.out, "{inner}Ok({ok_expr})");
            }
            let _ = writeln!(self.out, "{indent}}})?;");
            return;
        }
        if let HirExpr::Subset(base_expr, _) = set_expr {
            let base_v = self.emit_aval_expr(base_expr, env, mode, cache_expr, depth_expr, indent);
            let ev = self.fresh_tmp("_se");
            let _ = writeln!(
                self.out,
                "{indent}{base_v}.for_each_subset_fast(ctx.shapes(), bump, {bsp}, |{ev}| {{"
            );
            let inner = format!("{indent}    ");
            emit_inner(self, env, &inner, true, ev, None);
            if let Some(ok_expr) = tail_ok {
                let _ = writeln!(self.out, "{inner}Ok({ok_expr})");
            }
            let _ = writeln!(self.out, "{indent}}})?;");
            return;
        }
        let set_v = self.emit_aval_expr(set_expr, env, mode, cache_expr, depth_expr, indent);
        let ev = self.fresh_tmp("_el");
        let _ = writeln!(
            self.out,
            "{indent}{set_v}.for_each_elem(ctx.shapes(), bump, {bsp}, |{ev}| {{"
        );
        let inner = format!("{indent}    ");
        emit_inner(self, env, &inner, true, ev, None);
        if let Some(ok_expr) = tail_ok {
            let _ = writeln!(self.out, "{inner}Ok({ok_expr})");
        }
        let _ = writeln!(self.out, "{indent}}})?;");
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_for_each_binder<F>(
        &mut self,
        pat: &BinderPattern,
        set_expr: &'a HirExpr,
        b_span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
        tail_ok: Option<&str>,
        allow_filter_fusion: bool,
        emit_body: F,
    ) where
        F: FnOnce(&mut Self, &mut LocalEnv, &str, bool),
    {
        if allow_filter_fusion
            && let BinderPattern::Single(outer_lid) = *pat
            && let HirExpr::SetFilter {
                binder: fb, pred, ..
            } = set_expr
            && let BinderPattern::Single(inner_lid) = fb.pattern
            && !expr_can_div_mod_or_side_fx(pred)
            && !expr_calls_flagged_op(pred, &self.op_side_effect_or_overridable)
        {
            self.emit_base_set_iter(
                &fb.set,
                fb.span,
                true,
                env,
                mode,
                cache_expr,
                depth_expr,
                indent,
                tail_ok,
                |this, env, inner, in_closure, ev, dom_info| {
                    let pred_saved = env.clone();
                    env.bind_aval(inner_lid, ev.clone());
                    if let Some((fkey, scope, ref vv)) = dom_info
                        && !pure_func_key_uses_local(fkey, inner_lid)
                    {
                        env.bind_func_entry_val(fkey, scope, inner_lid, vv.clone());
                    }
                    let pv = this.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, inner);
                    *env = pred_saved;
                    let _ = writeln!(this.out, "{inner}if {pv} {{");
                    let body_i = format!("{inner}    ");
                    let body_saved = env.clone();
                    env.bind_aval(outer_lid, ev);
                    if let Some((fkey, scope, vv)) = dom_info
                        && !pure_func_key_uses_local(fkey, outer_lid)
                    {
                        env.bind_func_entry_val(fkey, scope, outer_lid, vv);
                    }
                    emit_body(this, env, &body_i, in_closure);
                    *env = body_saved;
                    let _ = writeln!(this.out, "{inner}}}");
                },
            );
            return;
        }
        self.emit_base_set_iter(
            set_expr,
            b_span,
            matches!(pat, BinderPattern::Single(_)),
            env,
            mode,
            cache_expr,
            depth_expr,
            indent,
            tail_ok,
            |this, env, inner, in_closure, ev, dom_info| {
                let body_saved = env.clone();
                this.emit_pattern_bind_local(pat, &ev, b_span, env, inner);
                if let BinderPattern::Single(lid) = *pat
                    && let Some((fkey, scope, vv)) = dom_info
                    && !pure_func_key_uses_local(fkey, lid)
                {
                    env.bind_func_entry_val(fkey, scope, lid, vv);
                }
                emit_body(this, env, inner, in_closure);
                *env = body_saved;
            },
        );
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::only_used_in_recursion
    )]
    fn emit_quant_nest(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        is_forall: bool,
        body: &'a HirExpr,
        span: Span,
        out_var: &str,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) {
        let stop_on = !is_forall;
        let saved_hoists = if idx > 0 && idx < binders.len() {
            let prev = env.hoists.clone();
            self.prepare_licm_hoists(body, &binders[idx..], env, indent);
            Some(prev)
        } else {
            None
        };
        let b = &binders[idx];
        let is_last = idx + 1 == binders.len();
        let tail_ok = if is_last {
            "true".to_owned()
        } else {
            format!("{out_var} != {stop_on}")
        };
        self.emit_for_each_binder(
            &b.pattern,
            &b.set,
            b.span,
            env,
            mode,
            cache_expr,
            depth_expr,
            indent,
            Some(&tail_ok),
            false,
            |this, env, inner, in_closure| {
                if is_last {
                    let bv = this.emit_bool_expr(body, env, mode, cache_expr, depth_expr, inner);
                    let cond = if is_forall { format!("!{bv}") } else { bv };
                    let stop_stmt = if in_closure {
                        "return Ok(false);"
                    } else {
                        "break;"
                    };
                    let _ = writeln!(
                        this.out,
                        "{inner}if {cond} {{ {out_var} = {stop_on}; {stop_stmt} }}"
                    );
                } else {
                    this.emit_quant_nest(
                        binders,
                        idx + 1,
                        is_forall,
                        body,
                        span,
                        out_var,
                        env,
                        mode,
                        cache_expr,
                        depth_expr,
                        inner,
                    );
                    if !in_closure {
                        let _ = writeln!(this.out, "{inner}if {out_var} == {stop_on} {{ break; }}");
                    }
                }
            },
        );
        if let Some(prev) = saved_hoists {
            env.hoists = prev;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_choose_expr(
        &mut self,
        binder: &'a Binder,
        body: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        if let Some(sc) = try_singleton_choose(binder, body) {
            let t = self.fresh_tmp("_chs");
            let saved = env.clone();
            match sc {
                SingletonChoose::Direct {
                    binder_pat,
                    elem,
                    pred,
                } => {
                    let ev = self.emit_aval_expr(elem, env, mode, cache_expr, depth_expr, indent);
                    self.emit_pattern_bind_local(binder_pat, &ev, binder.span, env, indent);
                    let ok = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, indent);
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if {ok} {{ {ev} }} else {{ return Err(fast_overflow_err({sp}, \"CHOOSE found no element satisfying predicate\")); }};"
                    );
                }
                SingletonChoose::Mapped {
                    outer_pat,
                    inner_pat,
                    init_expr,
                    map_expr,
                    pred,
                } => {
                    let iv =
                        self.emit_aval_expr(init_expr, env, mode, cache_expr, depth_expr, indent);
                    self.emit_pattern_bind_local(inner_pat, &iv, span, env, indent);
                    let mv =
                        self.emit_aval_expr(map_expr, env, mode, cache_expr, depth_expr, indent);
                    self.emit_pattern_bind_local(outer_pat, &mv, binder.span, env, indent);
                    let ok = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, indent);
                    let _ = writeln!(
                        self.out,
                        "{indent}let {t} = if {ok} {{ {mv} }} else {{ return Err(fast_overflow_err({sp}, \"CHOOSE found no element satisfying predicate\")); }};"
                    );
                }
            }
            *env = saved;
            return t;
        }

        if let Some(ArgExtremum {
            x_local,
            set,
            guard,
            key,
            find_max,
        }) = try_argmax_choose_with_spec(
            self.spec,
            &self.op_side_effect_or_overridable,
            binder,
            body,
        ) {
            let set_v = self.emit_aval_expr(set, env, mode, cache_expr, depth_expr, indent);
            let best_elem = self.fresh_tmp("_b_el");
            let best_key = self.fresh_tmp("_b_k");
            let res = self.fresh_tmp("_ares");
            let _ = writeln!(
                self.out,
                "{indent}let mut {best_elem}: Option<eistla_ir::AVal<'a>> = None;"
            );
            let _ = writeln!(self.out, "{indent}let mut {best_key}: i64 = 0;");
            let ev = self.fresh_tmp("_ae");
            let _ = writeln!(
                self.out,
                "{indent}{set_v}.for_each_elem(ctx.shapes(), bump, {}, |{ev}| {{",
                span_expr(binder.span)
            );
            let inner = format!("{indent}    ");
            let saved = env.clone();
            env.bind_aval(x_local, ev.clone());
            if let Some(g) = guard {
                let gv = self.emit_bool_expr(g, env, mode, cache_expr, depth_expr, &inner);
                let _ = writeln!(self.out, "{inner}if !{gv} {{ return Ok(true); }}");
            }
            let kv = self.emit_int_expr(key, env, mode, cache_expr, depth_expr, &inner);
            *env = saved;
            let cmp = if find_max { ">" } else { "<" };
            let _ = writeln!(
                self.out,
                r#"{inner}if {best_elem}.is_none() || {kv} {cmp} {best_key} {{
{inner}    {best_elem} = Some({ev});
{inner}    {best_key} = {kv};
{inner}}}
{inner}Ok(true)
{indent}}})?;
{indent}let {res} = {best_elem}.ok_or_else(|| fast_overflow_err({sp}, "CHOOSE found no element satisfying predicate"))?;"#
            );
            return res;
        }

        let set_v = self.emit_aval_expr(&binder.set, env, mode, cache_expr, depth_expr, indent);
        let t = self.fresh_tmp("_ch");
        let ev = self.fresh_tmp("_ce");
        let _ = writeln!(
            self.out,
            "{indent}let {t} = ctx.choose({set_v}, bump, {sp}, |{ev}| {{"
        );
        let inner = format!("{indent}    ");
        let saved = env.clone();
        self.emit_pattern_bind_local(&binder.pattern, &ev, binder.span, env, &inner);
        let pv = self.emit_bool_expr(body, env, mode, cache_expr, depth_expr, &inner);
        *env = saved;
        let _ = writeln!(self.out, "{inner}Ok({pv})");
        let _ = writeln!(self.out, "{indent}}})?;");
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_enum(
        &mut self,
        full_expr: &'a HirExpr,
        items: &'a [HirExpr],
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        if items.is_empty() {
            return "eistla_ir::AVal::empty_set()".to_owned();
        }
        if let Some(ssc) = try_const_small_set(full_expr) {
            return match ssc {
                SmallSetConst::IntMask(m) => format!("eistla_ir::AVal::int_set({m}u64)"),
                SmallSetConst::StrMask(m) => format!("eistla_ir::AVal::str_set({m}u64)"),
            };
        }
        let mut vs = Vec::with_capacity(items.len());
        for it in items {
            vs.push(self.emit_aval_expr(it, env, mode, cache_expr, depth_expr, indent));
        }
        let t = self.fresh_tmp("_set");
        let _ = writeln!(
            self.out,
            "{indent}let {t} = eistla_ir::AVal::make_set(&[{}], ctx.shapes(), bump, {})?;",
            vs.join(", "),
            span_expr(span)
        );
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_filter(
        &mut self,
        binder: &'a Binder,
        pred: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let saved = env.clone();
        self.prepare_licm_hoists(pred, std::slice::from_ref(binder), env, indent);
        let acc = self.fresh_tmp("_sf_acc");
        let t = self.fresh_tmp("_sf");
        let sp = span_expr(span);
        let _ = writeln!(
            self.out,
            "{indent}let mut {acc} = eistla_ir::BumpVec::new(bump);"
        );

        if let BinderPattern::Single(lid) = binder.pattern
            && let HirExpr::BinOp {
                op: BinOp::Range,
                lhs,
                rhs,
                ..
            } = &*binder.set
        {
            let lo = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
            let hi = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
            let nv = self.fresh_tmp("_fn");
            let ev = self.fresh_tmp("_fe");
            let _ = writeln!(self.out, "{indent}for {nv} in {lo}..={hi} {{");
            let inner = format!("{indent}    ");
            let _ = writeln!(self.out, "{inner}let {ev} = eistla_ir::AVal::int({nv});");
            env.bind_aval(lid, ev.clone());
            let pv = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, &inner);
            let _ = writeln!(self.out, "{inner}if {pv} {{ {acc}.push({ev}); }}");
            let _ = writeln!(self.out, "{indent}}}");
        } else if let BinderPattern::Single(lid) = binder.pattern
            && let HirExpr::Domain(f_expr, _) = &*binder.set
        {
            let f_v = self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
            let kv = self.fresh_tmp("_fdk");
            let vv = self.fresh_tmp("_fdv");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_entry(ctx.shapes(), {}, |{kv}, {vv}| {{",
                span_expr(binder.span)
            );
            let inner = format!("{indent}    ");
            env.bind_aval(lid, kv.clone());
            if let Some(fkey) = self.extract_func_key(f_expr)
                && !pure_func_key_uses_local(fkey, lid)
                && let Some(scope) = eval_mode_prime_scope(mode)
            {
                env.bind_func_entry_val(fkey, scope, lid, vv);
            }
            let pv = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, &inner);
            let _ = writeln!(self.out, "{inner}if {pv} {{ {acc}.push({kv}); }}");
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            *env = saved;
            let _ = writeln!(
                self.out,
                "{indent}let {t} = eistla_ir::AVal::canonicalize_sorted_unique_set_vec({acc});"
            );
            return t;
        } else if let HirExpr::Subset(base_expr, _) = &*binder.set {
            let base_v = self.emit_aval_expr(base_expr, env, mode, cache_expr, depth_expr, indent);
            let ev = self.fresh_tmp("_fse");
            let _ = writeln!(
                self.out,
                "{indent}{base_v}.for_each_subset_fast(ctx.shapes(), bump, {}, |{ev}| {{",
                span_expr(binder.span)
            );
            let inner = format!("{indent}    ");
            self.emit_pattern_bind_local(&binder.pattern, &ev, binder.span, env, &inner);
            let pv = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, &inner);
            let _ = writeln!(self.out, "{inner}if {pv} {{ {acc}.push({ev}); }}");
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            *env = saved;
            let _ = writeln!(
                self.out,
                "{indent}let {t} = eistla_ir::AVal::normalize_set_vec({acc}, ctx.shapes(), {sp})?;"
            );
            return t;
        } else {
            let set_v = self.emit_aval_expr(&binder.set, env, mode, cache_expr, depth_expr, indent);
            let ev = self.fresh_tmp("_fe");
            let _ = writeln!(
                self.out,
                "{indent}{set_v}.for_each_elem(ctx.shapes(), bump, {}, |{ev}| {{",
                span_expr(binder.span)
            );
            let inner = format!("{indent}    ");
            self.emit_pattern_bind_local(&binder.pattern, &ev, binder.span, env, &inner);
            let pv = self.emit_bool_expr(pred, env, mode, cache_expr, depth_expr, &inner);
            let _ = writeln!(self.out, "{inner}if {pv} {{ {acc}.push({ev}); }}");
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
        }
        *env = saved;
        let _ = writeln!(
            self.out,
            "{indent}let {t} = eistla_ir::AVal::canonicalize_sorted_unique_set_vec({acc});"
        );
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_map(
        &mut self,
        map_expr: &'a HirExpr,
        binders: &'a [Binder],
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let saved = env.clone();
        self.prepare_licm_hoists(map_expr, binders, env, indent);
        let acc = self.fresh_tmp("_sm_acc");
        let t = self.fresh_tmp("_sm");
        let _ = writeln!(
            self.out,
            "{indent}let mut {acc} = eistla_ir::BumpVec::new(bump);"
        );
        self.emit_set_map_nest(
            binders, 0, map_expr, &acc, env, mode, cache_expr, depth_expr, indent,
        );
        *env = saved;
        let _ = writeln!(
            self.out,
            "{indent}let {t} = eistla_ir::AVal::normalize_set_vec({acc}, ctx.shapes(), {})?;",
            span_expr(span)
        );
        t
    }

    fn set_map_allow_filter_fusion(
        &self,
        binders: &[Binder],
        idx: usize,
        map_expr: &HirExpr,
        env: &LocalEnv,
    ) -> bool {
        let b = &binders[idx];
        let (dom_inner, dom_outer) = if let BinderPattern::Single(outer_lid) = b.pattern
            && let HirExpr::SetFilter { binder: fb, .. } = &*b.set
            && let BinderPattern::Single(inner_lid) = fb.pattern
            && let HirExpr::Domain(dom_f, _) = &*fb.set
            && !crate::opt::expr_uses_local(dom_f, inner_lid)
            && !crate::opt::expr_uses_local(dom_f, outer_lid)
            && !expr_can_fail_or_side_fx(dom_f, Some((dom_f.as_ref(), inner_lid)))
        {
            let outer = if binders[idx + 1..]
                .iter()
                .any(|nb| crate::opt::pattern_binds_local(&nb.pattern, outer_lid))
            {
                None
            } else {
                Some((dom_f.as_ref(), outer_lid))
            };
            (Some((dom_f.as_ref(), inner_lid)), outer)
        } else {
            (None, None)
        };
        let mut inner_allow = Vec::new();
        if let HirExpr::SetFilter { binder: fb, .. } = &*b.set {
            Self::collect_pattern_locals(&fb.pattern, &mut inner_allow);
        }
        let mut all_map_allow = Vec::new();
        for nb in &binders[idx..] {
            Self::collect_pattern_locals(&nb.pattern, &mut all_map_allow);
        }
        let mut after_binders_safe = true;
        let mut prefix_allow = Vec::new();
        Self::collect_pattern_locals(&b.pattern, &mut prefix_allow);
        for nb in &binders[idx + 1..] {
            if expr_can_fail_or_side_fx(&nb.set, dom_outer)
                || expr_calls_flagged_op(&nb.set, &self.op_side_effect_or_overridable)
                || Self::expr_has_unsafe_env_local(&nb.set, env, &prefix_allow)
            {
                after_binders_safe = false;
                break;
            }
            Self::collect_pattern_locals(&nb.pattern, &mut prefix_allow);
        }
        let map_safe = !Self::expr_has_unsafe_env_local(map_expr, env, &all_map_allow);
        let body_is_total =
            map_safe && after_binders_safe && !expr_can_fail_or_side_fx(map_expr, dom_outer);
        let scalar_inner = if let HirExpr::SetFilter { binder: fb, .. } = &*b.set
            && let BinderPattern::Single(inner_lid) = fb.pattern
            && crate::opt::set_elements_are_finite_scalars(&fb.set)
        {
            Some(inner_lid)
        } else {
            None
        };
        let pred_safe = if let HirExpr::SetFilter { pred, .. } = &*b.set {
            !Self::expr_has_unsafe_env_local(pred, env, &inner_allow)
                && (crate::opt::expr_is_total_bool_with_scalar(pred, dom_inner, scalar_inner)
                    || body_is_total)
        } else {
            true
        };
        pred_safe
            && map_safe
            && !expr_can_div_mod_or_side_fx(map_expr)
            && !expr_calls_flagged_op(map_expr, &self.op_side_effect_or_overridable)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_set_map_nest(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        map_expr: &'a HirExpr,
        acc: &str,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) {
        if idx == binders.len() {
            let v = self.emit_aval_expr(map_expr, env, mode, cache_expr, depth_expr, indent);
            let _ = writeln!(self.out, "{indent}{acc}.push({v});");
            return;
        }
        let saved_hoists = if idx > 0 {
            let prev = env.hoists.clone();
            self.prepare_licm_hoists(map_expr, &binders[idx..], env, indent);
            Some(prev)
        } else {
            None
        };
        let b = &binders[idx];
        let allow_filter_fusion = self.set_map_allow_filter_fusion(binders, idx, map_expr, env);
        self.emit_for_each_binder(
            &b.pattern,
            &b.set,
            b.span,
            env,
            mode,
            cache_expr,
            depth_expr,
            indent,
            Some("true"),
            allow_filter_fusion,
            |this, env, inner, _in_closure| {
                this.emit_set_map_nest(
                    binders,
                    idx + 1,
                    map_expr,
                    acc,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    inner,
                );
            },
        );
        if let Some(prev) = saved_hoists {
            env.hoists = prev;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_func_ctor(
        &mut self,
        full_expr: &'a HirExpr,
        binders: &'a [Binder],
        body: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        if let Some(m) = try_func_with(full_expr)
            && !expr_calls_flagged_op(m.func, &self.op_side_effect_or_overridable)
            && !expr_calls_flagged_op(m.key, &self.op_side_effect_or_overridable)
            && !Self::expr_has_unsafe_env_local(m.func, env, &[])
            && !Self::expr_has_unsafe_env_local(m.key, env, &[])
        {
            let (fv, kv) = if m.func_first {
                let fv = self.emit_aval_expr(m.func, env, mode, cache_expr, depth_expr, indent);
                let _ = writeln!(self.out, "{indent}{fv}.ensure_is_func({sp})?;");
                let kv = self.emit_aval_expr(m.key, env, mode, cache_expr, depth_expr, indent);
                (fv, kv)
            } else {
                let kv = self.emit_aval_expr(m.key, env, mode, cache_expr, depth_expr, indent);
                let fv = self.emit_aval_expr(m.func, env, mode, cache_expr, depth_expr, indent);
                let _ = writeln!(self.out, "{indent}{fv}.ensure_is_func({sp})?;");
                (fv, kv)
            };
            let kv_valid = self.fresh_tmp("_fwith_k");
            let _ = writeln!(
                self.out,
                "{indent}let {kv_valid} = {fv}.validate_func_with_key({kv}, ctx.shapes(), bump, {sp})?;"
            );
            let vv = self.emit_aval_expr(m.val, env, mode, cache_expr, depth_expr, indent);
            let t = self.fresh_tmp("_fwith");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = {fv}.func_with_validated({kv_valid}, {vv}, ctx.shapes(), bump, {sp})?;"
            );
            return t;
        }
        if let Some(m) = try_func_without(full_expr)
            && !expr_calls_flagged_op(m.func, &self.op_side_effect_or_overridable)
            && !expr_calls_flagged_op(m.keys_set, &self.op_side_effect_or_overridable)
            && !Self::expr_has_unsafe_env_local(m.func, env, &[])
            && !Self::expr_has_unsafe_env_local(m.keys_set, env, &[])
        {
            let fv = self.emit_aval_expr(m.func, env, mode, cache_expr, depth_expr, indent);
            let _ = writeln!(self.out, "{indent}{fv}.ensure_is_func({sp})?;");
            let ksv = self.emit_aval_expr(m.keys_set, env, mode, cache_expr, depth_expr, indent);
            let _ = writeln!(self.out, "{indent}{ksv}.ensure_is_set({sp})?;");
            let t = self.fresh_tmp("_fwo");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = {fv}.func_without({ksv}, ctx.shapes(), bump, {sp})?;"
            );
            return t;
        }
        if let Some(m) = try_filtered_domain_func_ctor(full_expr)
            && !expr_calls_flagged_op(m.pred, &self.op_side_effect_or_overridable)
            && !Self::expr_has_unsafe_env_local(m.pred, env, &[m.y_local])
            && !expr_can_div_mod_or_side_fx(m.body)
            && !expr_calls_flagged_op(m.body, &self.op_side_effect_or_overridable)
            && !Self::expr_has_unsafe_env_local(m.body, env, &[m.x_local])
        {
            let saved = env.clone();
            let fv = self.emit_aval_expr(m.func, env, mode, cache_expr, depth_expr, indent);
            self.prepare_licm_hoists(m.body, binders, env, indent);
            let pairs = self.fresh_tmp("_ffpairs");
            let kv = self.fresh_tmp("_ffk");
            let vv = self.fresh_tmp("_ffv");
            let t = self.fresh_tmp("_func");
            let _ = writeln!(
                self.out,
                "{indent}let mut {pairs} = eistla_ir::BumpVec::new(bump);"
            );
            let _ = writeln!(
                self.out,
                "{indent}{fv}.for_each_entry(ctx.shapes(), {sp}, |{kv}, {vv}| {{"
            );
            let inner = format!("{indent}    ");
            let loop_saved = env.clone();
            env.bind_aval(m.y_local, kv.clone());
            if let Some(fkey) = self.extract_func_key(m.func)
                && !pure_func_key_uses_local(fkey, m.y_local)
                && let Some(scope) = eval_mode_prime_scope(mode)
            {
                env.bind_func_entry_val(fkey, scope, m.y_local, vv.clone());
            }
            let pv = self.emit_bool_expr(m.pred, env, mode, cache_expr, depth_expr, &inner);
            let _ = writeln!(self.out, "{inner}if {pv} {{");
            let body_indent = format!("{inner}    ");
            if m.x_local != m.y_local {
                env.bind_aval(m.x_local, kv.clone());
                if let Some(fkey) = self.extract_func_key(m.func)
                    && !pure_func_key_uses_local(fkey, m.x_local)
                    && let Some(scope) = eval_mode_prime_scope(mode)
                {
                    env.bind_func_entry_val(fkey, scope, m.x_local, vv);
                }
            }
            let bv = self.emit_aval_expr(m.body, env, mode, cache_expr, depth_expr, &body_indent);
            let _ = writeln!(self.out, "{body_indent}{pairs}.push(({kv}, {bv}));");
            let _ = writeln!(self.out, "{inner}}}");
            *env = loop_saved;
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = eistla_ir::AVal::finish_func_from_sorted_unique_vec({pairs}, ctx.shapes());"
            );
            *env = saved;
            return t;
        }
        if let Some(m) = try_domain_func_ctor(full_expr) {
            let saved = env.clone();
            let fv = self.emit_aval_expr(m.func, env, mode, cache_expr, depth_expr, indent);
            self.prepare_licm_hoists(m.body, binders, env, indent);
            let pairs = self.fresh_tmp("_dfpairs");
            let kv = self.fresh_tmp("_dfk");
            let vv = self.fresh_tmp("_dfv");
            let t = self.fresh_tmp("_func");
            let _ = writeln!(
                self.out,
                "{indent}let mut {pairs} = eistla_ir::BumpVec::new(bump);"
            );
            let _ = writeln!(
                self.out,
                "{indent}{fv}.for_each_entry(ctx.shapes(), {sp}, |{kv}, {vv}| {{"
            );
            let inner = format!("{indent}    ");
            let loop_saved = env.clone();
            env.bind_aval(m.x_local, kv.clone());
            if let Some(fkey) = self.extract_func_key(m.func)
                && !pure_func_key_uses_local(fkey, m.x_local)
                && let Some(scope) = eval_mode_prime_scope(mode)
            {
                env.bind_func_entry_val(fkey, scope, m.x_local, vv);
            }
            let bv = self.emit_aval_expr(m.body, env, mode, cache_expr, depth_expr, &inner);
            *env = loop_saved;
            let _ = writeln!(self.out, "{inner}{pairs}.push(({kv}, {bv}));");
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = eistla_ir::AVal::finish_func_from_sorted_unique_vec({pairs}, ctx.shapes());"
            );
            *env = saved;
            return t;
        }

        let saved = env.clone();
        self.prepare_licm_hoists(body, binders, env, indent);
        let t = self.fresh_tmp("_func");

        if binders.len() == 1
            && let BinderPattern::Single(lid) = binders[0].pattern
        {
            let b = &binders[0];
            if let HirExpr::BinOp {
                op: BinOp::Range,
                lhs,
                rhs,
                ..
            } = &*b.set
            {
                let lo = self.emit_int_expr(lhs, env, mode, cache_expr, depth_expr, indent);
                let hi = self.emit_int_expr(rhs, env, mode, cache_expr, depth_expr, indent);
                let vals = self.fresh_tmp("_fvals");
                let nv = self.fresh_tmp("_fn");
                let len_v = self.fresh_tmp("_flen");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = if {lo} > {hi} {{ eistla_ir::AVal::empty_seq() }} else {{"
                );
                let inner = format!("{indent}    ");
                let _ = writeln!(
                    self.out,
                    "{inner}let {len_v} = usize::try_from({hi}.saturating_sub({lo}).saturating_add(1)).unwrap_or(0).min(4096);"
                );
                let _ = writeln!(
                    self.out,
                    "{inner}let mut {vals} = eistla_ir::BumpVec::with_capacity(bump, {len_v});"
                );
                let _ = writeln!(self.out, "{inner}for {nv} in {lo}..={hi} {{");
                let ev = self.fresh_tmp("_fe");
                let _ = writeln!(
                    self.out,
                    "{inner}    let {ev} = eistla_ir::AVal::int({nv});"
                );
                env.bind_aval(lid, ev);
                let bv = self.emit_aval_expr(
                    body,
                    env,
                    mode,
                    cache_expr,
                    depth_expr,
                    &format!("{inner}    "),
                );
                let _ = writeln!(self.out, "{inner}    {vals}.push({bv});");
                let _ = writeln!(self.out, "{inner}}}");
                let _ = writeln!(
                    self.out,
                    "{inner}if {lo} == 1 {{ eistla_ir::AVal::from_seq_vec({vals}) }} else {{ eistla_ir::AVal::make_dense_int_func_vec({lo}, {vals}) }}"
                );
                let _ = writeln!(self.out, "{indent}}};");
                *env = saved;
                return t;
            }

            let dom_v = self.emit_aval_expr(&b.set, env, mode, cache_expr, depth_expr, indent);
            let vals = self.fresh_tmp("_fvals");
            let pairs = self.fresh_tmp("_fpairs");
            let lo_v = self.fresh_tmp("_flo");
            let hi_v = self.fresh_tmp("_fhi");
            let rn_v = self.fresh_tmp("_frn");
            let dk_v = self.fresh_tmp("_fdk");
            let len_v = self.fresh_tmp("_flen");
            let _ = writeln!(
                self.out,
                "{indent}let {t} = if let Some(({lo_v}, {hi_v})) = {dom_v}.try_as_int_range() {{"
            );
            let inner = format!("{indent}    ");
            let _ = writeln!(
                self.out,
                "{inner}if {lo_v} > {hi_v} {{ eistla_ir::AVal::empty_seq() }} else {{"
            );
            let _ = writeln!(
                self.out,
                "{inner}    let {len_v} = usize::try_from({hi_v}.saturating_sub({lo_v}).saturating_add(1)).unwrap_or(0).min(4096);"
            );
            let _ = writeln!(
                self.out,
                "{inner}    let mut {vals} = eistla_ir::BumpVec::with_capacity(bump, {len_v});"
            );
            let _ = writeln!(self.out, "{inner}    for {rn_v} in {lo_v}..={hi_v} {{");
            let r_elem = self.fresh_tmp("_fre");
            let _ = writeln!(
                self.out,
                "{inner}        let {r_elem} = eistla_ir::AVal::int({rn_v});"
            );
            env.bind_aval(lid, r_elem);
            let bv_rng = self.emit_aval_expr(
                body,
                env,
                mode,
                cache_expr,
                depth_expr,
                &format!("{inner}        "),
            );
            let _ = writeln!(self.out, "{inner}        {vals}.push({bv_rng});");
            let _ = writeln!(self.out, "{inner}    }}");
            let _ = writeln!(
                self.out,
                "{inner}    if {lo_v} == 1 {{ eistla_ir::AVal::from_seq_vec({vals}) }} else {{ eistla_ir::AVal::make_dense_int_func_vec({lo_v}, {vals}) }}"
            );
            let _ = writeln!(self.out, "{inner}}}");
            let _ = writeln!(self.out, "{indent}}} else {{");
            let bsp = span_expr(b.span);
            let _ = writeln!(self.out, "{inner}{dom_v}.ensure_is_set({bsp})?;");
            let _ = writeln!(
                self.out,
                "{inner}if !{dom_v}.is_finite() {{ return Err(eistla_ir::EvalError::new(eistla_ir::EvalErrorKind::InfiniteSet {{ message: \"Cannot construct function over infinite domain\".to_owned() }}, {bsp})); }}"
            );
            let _ = writeln!(
                self.out,
                "{inner}let mut {pairs} = eistla_ir::BumpVec::new(bump);"
            );
            let _ = writeln!(
                self.out,
                "{inner}{dom_v}.for_each_elem(ctx.shapes(), bump, {bsp}, |{dk_v}| {{"
            );
            env.bind_aval(lid, dk_v.clone());
            let bv_gen = self.emit_aval_expr(
                body,
                env,
                mode,
                cache_expr,
                depth_expr,
                &format!("{inner}    "),
            );
            let _ = writeln!(self.out, "{inner}    {pairs}.push(({dk_v}, {bv_gen}));");
            let _ = writeln!(self.out, "{inner}    Ok(true)");
            let _ = writeln!(self.out, "{inner}}})?;");
            let _ = writeln!(
                self.out,
                "{inner}eistla_ir::AVal::finish_func_from_ordered_vec({pairs}, {dom_v}, ctx.shapes(), {sp})?"
            );
            let _ = writeln!(self.out, "{indent}}};");
            *env = saved;
            return t;
        }

        let pairs = self.fresh_tmp("_fpairs");
        let _ = writeln!(
            self.out,
            "{indent}let mut {pairs} = eistla_ir::BumpVec::new(bump);"
        );
        let mut keys = Vec::with_capacity(binders.len());
        self.emit_func_ctor_nest(
            binders, 0, body, &pairs, &mut keys, env, mode, cache_expr, depth_expr, indent,
        );
        *env = saved;
        let _ = writeln!(
            self.out,
            "{indent}let {t} = eistla_ir::AVal::normalize_func_vec({pairs}, ctx.shapes(), {sp})?;"
        );
        t
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_func_ctor_nest(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        pairs: &str,
        keys: &mut Vec<String>,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) {
        if idx == binders.len() {
            let kv = if keys.len() == 1 {
                keys[0].clone()
            } else {
                let kt = self.fresh_tmp("_fk");
                let _ = writeln!(
                    self.out,
                    "{indent}let {kt} = eistla_ir::AVal::make_seq(&[{}], bump);",
                    keys.join(", ")
                );
                kt
            };
            let bv = self.emit_aval_expr(body, env, mode, cache_expr, depth_expr, indent);
            let _ = writeln!(self.out, "{indent}{pairs}.push(({kv}, {bv}));");
            return;
        }
        let b = &binders[idx];
        if let BinderPattern::Single(lid) = b.pattern
            && let HirExpr::Domain(f_expr, _) = &*b.set
        {
            let f_v = self.emit_aval_expr(f_expr, env, mode, cache_expr, depth_expr, indent);
            let kv = self.fresh_tmp("_fdk");
            let vv = self.fresh_tmp("_fdv");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_entry(ctx.shapes(), {}, |{kv}, {vv}| {{",
                span_expr(b.span)
            );
            let inner = format!("{indent}    ");
            let saved = env.clone();
            env.bind_aval(lid, kv.clone());
            if let Some(fkey) = self.extract_func_key(f_expr)
                && !pure_func_key_uses_local(fkey, lid)
                && let Some(scope) = eval_mode_prime_scope(mode)
            {
                env.bind_func_entry_val(fkey, scope, lid, vv);
            }
            keys.push(kv);
            self.emit_func_ctor_nest(
                binders,
                idx + 1,
                body,
                pairs,
                keys,
                env,
                mode,
                cache_expr,
                depth_expr,
                &inner,
            );
            keys.pop();
            *env = saved;
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            return;
        }
        if let HirExpr::Subset(base_expr, _) = &*b.set {
            let base_v = self.emit_aval_expr(base_expr, env, mode, cache_expr, depth_expr, indent);
            let ev = self.fresh_tmp("_fse");
            let _ = writeln!(
                self.out,
                "{indent}{base_v}.for_each_subset_fast(ctx.shapes(), bump, {}, |{ev}| {{",
                span_expr(b.span)
            );
            let inner = format!("{indent}    ");
            let saved = env.clone();
            self.emit_pattern_bind_local(&b.pattern, &ev, b.span, env, &inner);
            keys.push(ev);
            self.emit_func_ctor_nest(
                binders,
                idx + 1,
                body,
                pairs,
                keys,
                env,
                mode,
                cache_expr,
                depth_expr,
                &inner,
            );
            keys.pop();
            *env = saved;
            let _ = writeln!(self.out, "{inner}Ok(true)");
            let _ = writeln!(self.out, "{indent}}})?;");
            return;
        }
        let set_v = self.emit_aval_expr(&b.set, env, mode, cache_expr, depth_expr, indent);
        let bsp = span_expr(b.span);
        let _ = writeln!(self.out, "{indent}{set_v}.ensure_is_set({bsp})?;");
        let _ = writeln!(
            self.out,
            "{indent}if !{set_v}.is_finite() {{ return Err(eistla_ir::EvalError::new(eistla_ir::EvalErrorKind::InfiniteSet {{ message: \"Cannot construct function over infinite domain\".to_owned() }}, {bsp})); }}"
        );
        let ev = self.fresh_tmp("_fce");
        let _ = writeln!(
            self.out,
            "{indent}{set_v}.for_each_elem(ctx.shapes(), bump, {bsp}, |{ev}| {{"
        );
        let inner = format!("{indent}    ");
        let saved = env.clone();
        self.emit_pattern_bind_local(&b.pattern, &ev, b.span, env, &inner);
        keys.push(ev);
        self.emit_func_ctor_nest(
            binders,
            idx + 1,
            body,
            pairs,
            keys,
            env,
            mode,
            cache_expr,
            depth_expr,
            &inner,
        );
        keys.pop();
        *env = saved;
        let _ = writeln!(self.out, "{inner}Ok(true)");
        let _ = writeln!(self.out, "{indent}}})?;");
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn emit_builtin_aval(
        &mut self,
        op: BuiltinOp,
        args: &'a [HirExpr],
        span: Span,
        env: &mut LocalEnv,
        mode: EvalMode,
        cache_expr: &str,
        depth_expr: &str,
        indent: &str,
    ) -> String {
        let sp = span_expr(span);
        match op {
            BuiltinOp::Len if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_len");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::int(i64::try_from({v}.as_seq({sp})?.len()).map_err(|_| fast_overflow_err({sp}, \"Sequence length exceeds i64\"))?);"
                );
                t
            }
            BuiltinOp::Cardinality if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_card");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::int({v}.cardinality(ctx.shapes(), bump, {sp})?);"
                );
                t
            }
            BuiltinOp::IsFiniteSet if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_ifs");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::bool_val({v}.is_finite_set(ctx.shapes(), {sp})?);"
                );
                t
            }
            BuiltinOp::Head if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_hd");
                let _ = writeln!(self.out, "{indent}let {t} = {v}.seq_head({sp})?;");
                t
            }
            BuiltinOp::Tail if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_tl");
                let _ = writeln!(self.out, "{indent}let {t} = {v}.seq_tail({sp})?;");
                t
            }
            BuiltinOp::SubSeq if args.len() == 3 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let m = self.emit_int_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                let n = self.emit_int_expr(&args[2], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_ssq");
                let _ = writeln!(self.out, "{indent}let {t} = {s}.subseq({m}, {n}, {sp})?;");
                t
            }
            BuiltinOp::Append if args.len() == 2 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let e = self.emit_aval_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_app");
                let _ = writeln!(self.out, "{indent}let {t} = {s}.append({e}, bump, {sp})?;");
                t
            }
            BuiltinOp::SelectSeq if args.len() == 2 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let items_v = self.fresh_tmp("_sitems");
                let acc = self.fresh_tmp("_sel_acc");
                let el_v = self.fresh_tmp("_sel_el");
                let ok_v = self.fresh_tmp("_sel_ok");
                let t = self.fresh_tmp("_sel");
                let _ = writeln!(self.out, "{indent}let {items_v} = {s}.as_seq({sp})?;");
                let pre_sel_callable = match &args[1] {
                    HirExpr::Lambda { params, .. } if params.len() == 1 => None,
                    HirExpr::Lambda { .. } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}return Err(fast_type_err({sp}, \"SelectSeq predicate must take 1 argument\"));"
                        );
                        None
                    }
                    HirExpr::OpRef { op: pred_op, .. }
                        if self.has_compiled_fast_op(self.spec.op(*pred_op)) =>
                    {
                        let def = self.spec.op(*pred_op);
                        if !(def.params.len() == 1 && def.params[0].arity == 0) {
                            let _ = writeln!(
                                self.out,
                                "{indent}return Err(fast_type_err({sp}, \"SelectSeq predicate must take 1 argument\"));"
                            );
                        }
                        None
                    }
                    _ => {
                        let cb =
                            self.emit_arg_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                        let sel_c = self.fresh_tmp("_sel_c");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {sel_c} = match {cb} {{ FastVal::Callable(_c) => _c, _ => return Err(fast_type_err({sp}, \"SelectSeq second argument must be an operator or LAMBDA\")) }};"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}if eval.callable_arity(ctx, {sel_c}) != Some(1) {{ return Err(fast_type_err({sp}, \"SelectSeq predicate must take 1 argument\")); }}"
                        );
                        Some(sel_c)
                    }
                };
                let _ = writeln!(
                    self.out,
                    "{indent}let mut {acc} = eistla_ir::BumpVec::with_capacity(bump, {items_v}.len());"
                );
                let _ = writeln!(self.out, "{indent}for &{el_v} in {items_v} {{");
                let inner = format!("{indent}    ");
                match &args[1] {
                    HirExpr::Lambda { params, body, .. } if params.len() == 1 => {
                        let saved = env.clone();
                        env.bind_aval(params[0], el_v.clone());
                        let pv =
                            self.emit_bool_expr(body, env, mode, cache_expr, depth_expr, &inner);
                        *env = saved;
                        let _ = writeln!(self.out, "{inner}if {pv} {{ {acc}.push({el_v}); }}");
                    }
                    HirExpr::Lambda { .. } => {}
                    HirExpr::OpRef { op: pred_op, .. }
                        if self.has_compiled_fast_op(self.spec.op(*pred_op)) =>
                    {
                        let def = self.spec.op(*pred_op);
                        if def.params.len() == 1 && def.params[0].arity == 0 {
                            let (sv_expr, ip_expr, ce, d_expr) =
                                self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                            let fname = Self::fn_path_op(def);
                            let _ = writeln!(
                                self.out,
                                "{inner}let {ok_v} = {fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, {el_v}, {sp}, {d_expr} + 1)?.as_bool({sp})?;"
                            );
                            let _ =
                                writeln!(self.out, "{inner}if {ok_v} {{ {acc}.push({el_v}); }}");
                        }
                    }
                    _ => {
                        let sel_c = pre_sel_callable.as_deref().unwrap();
                        let (sv_expr, ip_expr, ce, d_expr) =
                            self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                        let _ = writeln!(
                            self.out,
                            "{inner}let {ok_v} = eval.invoke_callable_fast(ctx, bump, {ce}, {sel_c}, &[FastVal::Val({el_v})], {sv_expr}, {ip_expr}, {sp}, {d_expr})?.as_bool({sp})?;"
                        );
                        let _ = writeln!(self.out, "{inner}if {ok_v} {{ {acc}.push({el_v}); }}");
                    }
                }
                let _ = writeln!(self.out, "{indent}}}");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = if {acc}.is_empty() {{ eistla_ir::AVal::empty_seq() }} else {{ eistla_ir::AVal::from_seq_vec({acc}) }};"
                );
                t
            }
            BuiltinOp::Seq if args.len() == 1 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_sqs");
                let _ = writeln!(self.out, "{indent}{s}.ensure_is_set({sp})?;");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = eistla_ir::AVal::make_seq_set({s}, bump);"
                );
                t
            }
            BuiltinOp::Print if args.len() == 2 => {
                let out_v =
                    self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let ret_v =
                    self.emit_aval_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_prt");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = ctx.eval_print({out_v}, {ret_v});"
                );
                t
            }
            BuiltinOp::PrintT if args.len() == 1 => {
                let out_v =
                    self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_prtt");
                let _ = writeln!(self.out, "{indent}let {t} = ctx.eval_print_t({out_v});");
                t
            }
            BuiltinOp::Assert if args.len() == 2 => {
                let c = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let msg = self.emit_aval_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_ass");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = ctx.eval_assert({c}.as_bool({sp})?, {msg}, {sp})?;"
                );
                t
            }
            BuiltinOp::Permutations if args.len() == 1 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_perm");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = ctx.eval_permutations({s}, bump, {sp})?;"
                );
                t
            }
            BuiltinOp::RandomElement if args.len() == 1 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_rnd");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t} = ctx.eval_random_element({s}, bump, {sp})?;"
                );
                t
            }
            BuiltinOp::SortSeq if args.len() == 2 => {
                let s = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let _ = writeln!(self.out, "{indent}let _ = {s}.as_seq({sp})?;");
                let sa = self.fresh_tmp("_sa");
                let sb = self.fresh_tmp("_sb");
                let t = self.fresh_tmp("_srt");
                let inner = format!("{indent}    ");
                match &args[1] {
                    HirExpr::Lambda { params, body, .. } if params.len() == 2 => {
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = ctx.sort_seq({s}, bump, {sp}, &mut |{sa}, {sb}| {{"
                        );
                        let saved = env.clone();
                        env.bind_aval(params[0], sa);
                        env.bind_aval(params[1], sb);
                        let bv =
                            self.emit_bool_expr(body, env, mode, cache_expr, depth_expr, &inner);
                        *env = saved;
                        let _ = writeln!(self.out, "{inner}Ok({bv})");
                        let _ = writeln!(self.out, "{indent}}})?;");
                    }
                    HirExpr::Lambda { .. } => {
                        let _ = writeln!(
                            self.out,
                            "{indent}return Err(fast_type_err({sp}, \"SortSeq comparator must take 2 arguments\"));"
                        );
                        let _ = writeln!(self.out, "{indent}let {t} = {s};");
                    }
                    HirExpr::OpRef { op: cmp_op, .. }
                        if self.has_compiled_fast_op(self.spec.op(*cmp_op)) =>
                    {
                        let def = self.spec.op(*cmp_op);
                        if def.params.len() == 2 && def.params.iter().all(|p| p.arity == 0) {
                            let fname = Self::fn_path_op(def);
                            let _ = writeln!(
                                self.out,
                                "{indent}let {t} = ctx.sort_seq({s}, bump, {sp}, &mut |{sa}, {sb}| {{"
                            );
                            let (sv_expr, ip_expr, ce, d_expr) =
                                self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                            let _ = writeln!(
                                self.out,
                                "{inner}{fname}(eval, ctx, bump, {ce}, {sv_expr}, {ip_expr}, {sa}, {sb}, {sp}, {d_expr} + 1)?.as_bool({sp})"
                            );
                            let _ = writeln!(self.out, "{indent}}})?;");
                        } else {
                            let _ = writeln!(
                                self.out,
                                "{indent}return Err(fast_type_err({sp}, \"SortSeq comparator must take 2 arguments\"));"
                            );
                            let _ = writeln!(self.out, "{indent}let {t} = {s};");
                        }
                    }
                    _ => {
                        let cb =
                            self.emit_arg_expr(&args[1], env, mode, cache_expr, depth_expr, indent);
                        let srt_c = self.fresh_tmp("_srt_c");
                        let _ = writeln!(
                            self.out,
                            "{indent}let {srt_c} = match {cb} {{ FastVal::Callable(_c) => _c, _ => return Err(fast_type_err({sp}, \"SortSeq second argument must be an operator or LAMBDA\")) }};"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}if eval.callable_arity(ctx, {srt_c}) != Some(2) {{ return Err(fast_type_err({sp}, \"SortSeq comparator must take 2 arguments\")); }}"
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}let {t} = ctx.sort_seq({s}, bump, {sp}, &mut |{sa}, {sb}| {{"
                        );
                        let (sv_expr, ip_expr, ce, d_expr) =
                            self.emit_split_sv_cache(mode, cache_expr, depth_expr, &inner);
                        let _ = writeln!(
                            self.out,
                            "{inner}eval.invoke_callable_fast(ctx, bump, {ce}, {srt_c}, &[FastVal::Val({sa}), FastVal::Val({sb})], {sv_expr}, {ip_expr}, {sp}, {d_expr})?.as_bool({sp})"
                        );
                        let _ = writeln!(self.out, "{indent}}})?;");
                    }
                }
                t
            }
            BuiltinOp::ToString if args.len() == 1 => {
                let v = self.emit_aval_expr(&args[0], env, mode, cache_expr, depth_expr, indent);
                let t = self.fresh_tmp("_str");
                let _ = writeln!(self.out, "{indent}let {t} = ctx.eval_to_string({v});");
                t
            }
            BuiltinOp::Any => {
                let t = self.fresh_tmp("_any");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = return Err(EvalError::new(EvalErrorKind::InfiniteSet {{ message: \"TLC!Any cannot be evaluated directly\".to_owned() }}, {sp}));"
                );
                t
            }
            _ => {
                let t = self.fresh_tmp("_bi_err");
                let _ = writeln!(
                    self.out,
                    "{indent}let {t}: eistla_ir::AVal<'a> = return Err(fast_type_err({sp}, \"Invalid built-in arity\"));"
                );
                t
            }
        }
    }

    // -----------------------------------------------------------------------
    // Compiled Action Solvers (fast_act_<id>_<name>)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_lines)]
    fn emit_fast_actions(&mut self) {
        for op in &self.spec.ops {
            let idx = usize::from(op.id.0);
            if !self.analysis.can_bind_fast_act[idx] {
                continue;
            }
            let bucket = Self::cgu_bucket(idx);
            let fname = Self::fn_name_act(op);
            let first_order = op.params.iter().all(|p| p.arity == 0);
            let ast_size = self.analysis.op_ast_size[idx];

            self.with_cgu_bucket(bucket, |this| {
                if ast_size > 80 {
                    let _ = writeln!(this.out, "#[inline(never)]");
                }
                let _ = writeln!(
                    this.out,
                    "#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                );
                let _ = writeln!(this.out, "pub(super) fn {fname}<'r, 'c, 's, 'a>(");
                let _ = writeln!(this.out, "    solver: &mut FastActSolver<'r, 'c, 's, 'a>,");
                for p in &op.params {
                    if first_order {
                        let _ = writeln!(this.out, "    l_{}: eistla_ir::AVal<'a>,", p.local.0);
                    } else {
                        let _ = writeln!(this.out, "    l_{}: FastVal<'a>,", p.local.0);
                    }
                }
                let _ = writeln!(this.out, "    span: Span,");
                let _ = writeln!(
                    this.out,
                    "    cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),"
                );
                let _ = writeln!(this.out, ") -> EvalResult<bool> {{");
                let _ = writeln!(
                    this.out,
                    "    if solver.depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err(span)); }}"
                );
                let _ = writeln!(
                    this.out,
                    "    let resolved = solver.ctx.resolve_op(OpId({}));",
                    op.id.0
                );
                let _ = writeln!(this.out, "    if resolved != OpId({}) {{", op.id.0);
                let _ = writeln!(this.out, "        let _eval = solver.eval;");
                if op.params.is_empty() {
                    let _ = writeln!(
                        this.out,
                        "        return _eval.dispatch_act_fast(solver, resolved, &[], span, cont);"
                    );
                } else {
                    let _ = write!(this.out, "        let _ov = [");
                    for p in &op.params {
                        if first_order {
                            let _ = write!(this.out, "FastVal::Val(l_{}), ", p.local.0);
                        } else {
                            let _ = write!(this.out, "l_{}, ", p.local.0);
                        }
                    }
                    let _ = writeln!(this.out, "];");
                    let _ = writeln!(
                        this.out,
                        "        return _eval.dispatch_act_fast(solver, resolved, &_ov, span, cont);"
                    );
                }
                let _ = writeln!(this.out, "    }}");

                match &op.body {
                    OpBody::Expr(expr) => {
                        let op_name = escape_rust_str(&op.name);
                        let _ = writeln!(this.out, "    let _saved_action = solver.cur_action;");
                        if op.level == OpLevel::Action
                            && !matches!(
                                expr,
                                HirExpr::Or(_, _) | HirExpr::And(_, _) | HirExpr::Exists { .. }
                            )
                        {
                            let _ = writeln!(
                                this.out,
                                "    if !solver.is_init && solver.cur_action.is_none() {{ solver.cur_action = Some((\"{op_name}\", {})); }}",
                                span_expr(op.span)
                            );
                        }
                        let _ = writeln!(this.out, "    solver.depth += 1;");
                        let mut env = LocalEnv::new();
                        for p in &op.params {
                            let pname = format!("l_{}", p.local.0);
                            if first_order {
                                env.bind_aval(p.local, pname);
                            } else {
                                env.bind_fastval(p.local, pname);
                            }
                        }
                        let _ = writeln!(this.out, "    let _res = fast_frame(");
                        let _ = writeln!(this.out, "        (|| -> EvalResult<bool> {{");
                        this.emit_act_expr(expr, "solver", &mut env, "cont(solver)", "            ");
                        let _ = writeln!(this.out, "        }})(),");
                        let _ = writeln!(this.out, "        \"{op_name}\",");
                        let _ = writeln!(this.out, "        span,");
                        let _ = writeln!(this.out, "    );");
                        let _ = writeln!(this.out, "    solver.depth -= 1;");
                        let _ = writeln!(this.out, "    solver.cur_action = _saved_action;");
                        let _ = writeln!(this.out, "    _res");
                    }
                    _ => {
                        let _ = writeln!(this.out, "    Ok(true)");
                    }
                }
                let _ = writeln!(this.out, "}}\n");
            });
        }
    }

    fn emit_act_expr(
        &mut self,
        expr: &'a HirExpr,
        solver_var: &str,
        env: &mut LocalEnv,
        cont_body: &str,
        indent: &str,
    ) {
        if solver_var == "solver" {
            let _ = writeln!(self.out, "{indent}let eval = solver.eval;");
            let _ = writeln!(self.out, "{indent}let ctx = solver.ctx;");
            let _ = writeln!(self.out, "{indent}let bump = solver.bump;");
            self.emit_act_expr_inner(expr, env, cont_body, indent);
        } else {
            let _ = writeln!(self.out, "{indent}{{");
            let _ = writeln!(self.out, "{indent}    let solver = &mut {solver_var};");
            let _ = writeln!(self.out, "{indent}    let eval = solver.eval;");
            let _ = writeln!(self.out, "{indent}    let ctx = solver.ctx;");
            let _ = writeln!(self.out, "{indent}    let bump = solver.bump;");
            self.emit_act_expr_inner(expr, env, cont_body, &format!("{indent}    "));
            let _ = writeln!(self.out, "{indent}}}");
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_act_expr_inner(
        &mut self,
        expr: &'a HirExpr,
        env: &mut LocalEnv,
        cont_body: &str,
        indent: &str,
    ) {
        match expr {
            HirExpr::Bool(true) => {
                let _ = writeln!(self.out, "{indent}{cont_body}");
            }
            HirExpr::Bool(false) => {
                let _ = writeln!(self.out, "{indent}Ok(true)");
            }
            HirExpr::And(items, _) => {
                self.emit_act_conj(items, 0, env, cont_body, indent);
            }
            HirExpr::Or(items, _) => {
                let lbl = self.fresh_lbl("or_act");
                let _ = writeln!(self.out, "{indent}{lbl}: {{");
                let inner = format!("{indent}    ");
                let mark = self.fresh_tmp("_omk");
                let sa = self.fresh_tmp("_osa");
                for it in items {
                    let _ = writeln!(self.out, "{inner}let {mark} = solver.mark();");
                    let _ = writeln!(self.out, "{inner}let {sa} = solver.cur_action;");
                    self.emit_act_or_label(it, &inner);
                    let r = self.fresh_tmp("_or_r");
                    let _ = writeln!(self.out, "{inner}let {r} = (|| -> EvalResult<bool> {{");
                    self.emit_act_expr_inner(
                        it,
                        &mut env.clone(),
                        cont_body,
                        &format!("{inner}    "),
                    );
                    let _ = writeln!(self.out, "{inner}}})();");
                    let _ = writeln!(self.out, "{inner}solver.cur_action = {sa};");
                    let _ = writeln!(self.out, "{inner}solver.rollback({mark});");
                    let _ = writeln!(self.out, "{inner}if !{r}? {{ break {lbl} Ok(false); }}");
                }
                let _ = writeln!(self.out, "{inner}Ok(true)");
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::Exists { binders, body, .. } => {
                self.emit_act_exists(binders, 0, body, env, cont_body, indent);
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let c = self.emit_bool_expr(
                    cond,
                    env,
                    EvalMode::Action { in_prime: false },
                    "",
                    "solver.depth",
                    indent,
                );
                let _ = writeln!(self.out, "{indent}if {c} {{");
                self.emit_act_expr_inner(
                    then_br,
                    &mut env.clone(),
                    cont_body,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}}} else {{");
                self.emit_act_expr_inner(
                    else_br,
                    &mut env.clone(),
                    cont_body,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::Implies(lhs, rhs, _) => {
                let c = self.emit_bool_expr(
                    lhs,
                    env,
                    EvalMode::Action { in_prime: false },
                    "",
                    "solver.depth",
                    indent,
                );
                let _ = writeln!(self.out, "{indent}if {c} {{");
                self.emit_act_expr_inner(
                    rhs,
                    &mut env.clone(),
                    cont_body,
                    &format!("{indent}    "),
                );
                let _ = writeln!(self.out, "{indent}}} else {{");
                let _ = writeln!(self.out, "{indent}    {cont_body}");
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::Case { arms, other, span } => {
                let lbl = self.fresh_lbl("case_act");
                let _ = writeln!(self.out, "{indent}{lbl}: {{");
                let inner = format!("{indent}    ");
                for (c, b) in arms {
                    let cv = self.emit_bool_expr(
                        c,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        &inner,
                    );
                    let _ = writeln!(self.out, "{inner}if {cv} {{");
                    let br = self.fresh_tmp("_cr");
                    let _ = writeln!(self.out, "{inner}    let {br} = (|| -> EvalResult<bool> {{");
                    self.emit_act_expr_inner(
                        b,
                        &mut env.clone(),
                        cont_body,
                        &format!("{inner}        "),
                    );
                    let _ = writeln!(self.out, "{inner}    }})()?;");
                    let _ = writeln!(self.out, "{inner}    break {lbl} Ok({br});");
                    let _ = writeln!(self.out, "{inner}}}");
                }
                if let Some(o) = other {
                    self.emit_act_expr_inner(o, &mut env.clone(), cont_body, &inner);
                } else {
                    let _ = writeln!(
                        self.out,
                        "{inner}Err(fast_overflow_err({}, \"CASE expression had no matching arm and no OTHER\"))",
                        span_expr(*span)
                    );
                }
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::Let { defs, body, .. } => {
                let _ = writeln!(self.out, "{indent}{{");
                let inner = format!("{indent}    ");
                let mut child_env = env.clone();
                self.setup_let_defs(
                    defs,
                    &mut child_env,
                    EvalMode::Action { in_prime: false },
                    &inner,
                );
                self.emit_act_expr_inner(body, &mut child_env, cont_body, &inner);
                let _ = writeln!(self.out, "{indent}}}");
            }
            HirExpr::OpCall { op, args, span } => {
                let def = self.spec.op(*op);
                let first_order = def.params.iter().all(|p| p.arity == 0);
                let sp = span_expr(*span);
                let lazy_plan = self.plan_lazy_op_call(*op, args, env, false, true);
                let emit_compiled_act_with_vars =
                    |this: &mut Self, call_indent: &str, arg_vars: &[String]| {
                        if this.analysis.can_bind_fast_act[usize::from(op.0)] {
                            let fname = Self::fn_path_act(def);
                            let _ = write!(this.out, "{call_indent}{fname}(solver, ");
                            for av in arg_vars {
                                let _ = write!(this.out, "{av}, ");
                            }
                            let _ = writeln!(
                                this.out,
                                "{sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})"
                            );
                        } else if !this.has_compiled_fast_op(def) {
                            let ok_v = this.fresh_tmp("_opok");
                            let args_vec_v = this.fresh_tmp("_targs");
                            let _ = write!(this.out, "{call_indent}let {args_vec_v} = [");
                            for av in arg_vars {
                                if first_order {
                                    let _ = write!(this.out, "FastVal::Val({av}), ");
                                } else {
                                    let _ = write!(this.out, "{av}, ");
                                }
                            }
                            let _ = writeln!(this.out, "];");
                            if this.op_side_effect_or_overridable[usize::from(op.0)] && first_order
                            {
                                let inner = format!("{call_indent}    ");
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}if ctx.op_is_state_or_const(OpId({})) {{",
                                    op.0
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{inner}let {ok_v} = {{ let _d = solver.depth; let (_sv, _ca) = solver.split_sv_cache(); eval.dispatch_op_fast(ctx, bump, _ca, OpId({}), &_sv, false, &{args_vec_v}, {sp}, _d + 1)?.as_bool({sp})? }};",
                                    op.0
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{inner}if {ok_v} {{ {cont_body} }} else {{ Ok(true) }}"
                                );
                                let _ = writeln!(this.out, "{call_indent}}} else {{");
                                let _ = writeln!(
                                    this.out,
                                    "{inner}eval.dispatch_act_fast(solver, OpId({}), &{args_vec_v}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})",
                                    op.0
                                );
                                let _ = writeln!(this.out, "{call_indent}}}");
                            } else if this.op_side_effect_or_overridable[usize::from(op.0)]
                                || this.analysis.op_has_cyclic_zero_ary_let[usize::from(op.0)]
                            {
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}eval.dispatch_act_fast(solver, OpId({}), &{args_vec_v}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})",
                                    op.0
                                );
                            } else {
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}let {ok_v} = {{ let _d = solver.depth; let (_sv, _ca) = solver.split_sv_cache(); eval.dispatch_op_fast(ctx, bump, _ca, OpId({}), &_sv, false, &{args_vec_v}, {sp}, _d + 1)?.as_bool({sp})? }};",
                                    op.0
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}if {ok_v} {{ {cont_body} }} else {{ Ok(true) }}"
                                );
                            }
                        } else {
                            let op_eval_fn = Self::fn_path_op(def);
                            let op_name = escape_rust_str(&def.name);
                            let ok_v = this.fresh_tmp("_opok");
                            let mut arg_str = String::new();
                            for av in arg_vars {
                                let _ = write!(arg_str, "{av}, ");
                            }
                            if this.op_side_effect_or_overridable[usize::from(op.0)] && first_order
                            {
                                let inner = format!("{call_indent}    ");
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}if ctx.op_is_state_or_const(OpId({})) {{",
                                    op.0
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{inner}let {ok_v} = {{ let _d = solver.depth; let (_sv, _ca) = solver.split_sv_cache(); fast_frame({op_eval_fn}(eval, ctx, bump, _ca, &_sv, false, {arg_str}{sp}, _d + 1), \"{op_name}\", {sp})?.as_bool({sp})? }};"
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{inner}if {ok_v} {{ {cont_body} }} else {{ Ok(true) }}"
                                );
                                let _ = writeln!(this.out, "{call_indent}}} else {{");
                                if arg_vars.is_empty() {
                                    let _ = writeln!(
                                        this.out,
                                        "{inner}eval.dispatch_act_fast(solver, OpId({}), &[], {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})",
                                        op.0
                                    );
                                } else {
                                    let args_vec_v = this.fresh_tmp("_fargs");
                                    let _ = write!(this.out, "{inner}let {args_vec_v} = [");
                                    for av in arg_vars {
                                        let _ = write!(this.out, "FastVal::Val({av}), ");
                                    }
                                    let _ = writeln!(this.out, "];");
                                    let _ = writeln!(
                                        this.out,
                                        "{inner}eval.dispatch_act_fast(solver, OpId({}), &{args_vec_v}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})",
                                        op.0
                                    );
                                }
                                let _ = writeln!(this.out, "{call_indent}}}");
                            } else if this.op_side_effect_or_overridable[usize::from(op.0)]
                                || this.analysis.op_has_cyclic_zero_ary_let[usize::from(op.0)]
                            {
                                let args_vec_v = this.fresh_tmp("_fargs");
                                let _ = write!(this.out, "{call_indent}let {args_vec_v} = [");
                                for av in arg_vars {
                                    let _ = write!(this.out, "{av}, ");
                                }
                                let _ = writeln!(this.out, "];");
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}eval.dispatch_act_fast(solver, OpId({}), &{args_vec_v}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})",
                                    op.0
                                );
                            } else {
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}let {ok_v} = {{ let _d = solver.depth; let (_sv, _ca) = solver.split_sv_cache(); fast_frame({op_eval_fn}(eval, ctx, bump, _ca, &_sv, false, {arg_str}{sp}, _d + 1), \"{op_name}\", {sp})?.as_bool({sp})? }};"
                                );
                                let _ = writeln!(
                                    this.out,
                                    "{call_indent}if {ok_v} {{ {cont_body} }} else {{ Ok(true) }}"
                                );
                            }
                        }
                    };
                let emit_compiled_act =
                    |this: &mut Self,
                     call_env: &mut LocalEnv,
                     call_indent: &str,
                     arg_eval: &[ArgEval],
                     eval_order: &[usize]| {
                        let mut arg_vars = vec![String::new(); args.len()];
                        for (i, &ae) in arg_eval.iter().enumerate() {
                            if first_order && ae == ArgEval::SkipUnused {
                                "eistla_ir::AVal::bool_val(false)".clone_into(&mut arg_vars[i]);
                            }
                        }
                        for &i in eval_order {
                            arg_vars[i] = if first_order {
                                this.emit_aval_expr(
                                    &args[i],
                                    call_env,
                                    EvalMode::Action { in_prime: false },
                                    "",
                                    "solver.depth",
                                    call_indent,
                                )
                            } else {
                                this.emit_arg_expr(
                                    &args[i],
                                    call_env,
                                    EvalMode::Action { in_prime: false },
                                    "",
                                    "solver.depth",
                                    call_indent,
                                )
                            };
                        }
                        emit_compiled_act_with_vars(this, call_indent, &arg_vars);
                    };
                let emit_lazy_dyn_act =
                    |this: &mut Self, call_env: &mut LocalEnv, call_indent: &str| {
                        let dargs = this.emit_lazy_dargs_call_inputs(
                            args,
                            call_env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            call_indent,
                        );
                        let eval_ref = this.fresh_tmp("_er");
                        let dargs_v = this.fresh_tmp("_dargs");
                        let dst_v = this.fresh_tmp("_dst");
                        let dres_v = this.fresh_tmp("_dres");
                        let _ = writeln!(this.out, "{call_indent}{{");
                        let inner = format!("{call_indent}    ");
                        let _ = writeln!(this.out, "{inner}let {eval_ref} = solver.eval;");
                        let _ =
                            writeln!(this.out, "{inner}let {dargs_v} = [{}];", dargs.join(", "));
                        let _ = writeln!(
                            this.out,
                            "{inner}let mut {dst_v} = FastDynActState {{ solver, locals: Vec::new() }};"
                        );
                        let _ = writeln!(
                            this.out,
                            "{inner}let {dres_v} = {eval_ref}.solve_op_dyn_with_dargs(&mut {dst_v}, OpId({}), &{dargs_v}, {sp}, &mut |_st2| {{",
                            op.0
                        );
                        let inner2 = format!("{inner}    ");
                        let _ = writeln!(this.out, "{inner2}let solver = &mut *_st2.solver;");
                        let _ = writeln!(this.out, "{inner2}let eval = solver.eval;");
                        let _ = writeln!(this.out, "{inner2}let ctx = solver.ctx;");
                        let _ = writeln!(this.out, "{inner2}let bump = solver.bump;");
                        let _ = writeln!(this.out, "{inner2}let _ = (eval, ctx, bump);");
                        let _ = writeln!(this.out, "{inner2}{cont_body}");
                        let _ = writeln!(this.out, "{inner}}});");
                        let _ = writeln!(this.out, "{inner}let solver = {dst_v}.solver;");
                        let _ = writeln!(this.out, "{inner}let ctx = solver.ctx;");
                        let _ = writeln!(this.out, "{inner}let _ = ctx;");
                        let _ = writeln!(this.out, "{inner}{dres_v}");
                        let _ = writeln!(this.out, "{call_indent}}}");
                    };
                match lazy_plan {
                    LazyCallPlan::EagerCompiled {
                        arg_eval,
                        eval_order,
                    } => {
                        emit_compiled_act(self, env, indent, &arg_eval, &eval_order);
                    }
                    LazyCallPlan::LazyDynamic | LazyCallPlan::FuncWith { .. } => {
                        emit_lazy_dyn_act(self, env, indent);
                    }
                    LazyCallPlan::CompiledUnlessOverridden {
                        guard_ops,
                        require_complete_cur,
                        arg_eval,
                        eval_order,
                    } => {
                        let inner = format!("{indent}    ");
                        let mut cond_parts: Vec<String> = guard_ops
                            .iter()
                            .map(|g| format!("ctx.resolve_op(OpId({0})) == OpId({0})", g.0))
                            .collect();
                        if require_complete_cur {
                            cond_parts.push("!solver.is_init".to_owned());
                        }
                        let cond = cond_parts.join(" && ");
                        let _ = writeln!(self.out, "{indent}if {cond} {{");
                        let mut c_env = env.clone();
                        emit_compiled_act(self, &mut c_env, &inner, &arg_eval, &eval_order);
                        let _ = writeln!(self.out, "{indent}}} else {{");
                        emit_lazy_dyn_act(self, env, &inner);
                        let _ = writeln!(self.out, "{indent}}}");
                    }
                    LazyCallPlan::SpeculativeCompiled {
                        guard_ops,
                        require_complete_cur,
                        fastval_guards,
                        arg_eval,
                        eval_order,
                    } => {
                        let act_mode = EvalMode::Action { in_prime: false };
                        if let Some(memo_checks) =
                            Self::speculative_memo_checks(args, &arg_eval, env, act_mode)
                        {
                            let inner = format!("{indent}    ");
                            let arg_vars = self.emit_speculative_arg_guard(
                                &guard_ops,
                                require_complete_cur,
                                &fastval_guards,
                                &memo_checks,
                                &arg_eval,
                                &eval_order,
                                args,
                                env,
                                act_mode,
                                "",
                                "solver.depth",
                                indent,
                                "",
                            );
                            emit_compiled_act_with_vars(self, &inner, &arg_vars);
                            let _ = writeln!(self.out, "{indent}}} else {{");
                            emit_lazy_dyn_act(self, env, &inner);
                            let _ = writeln!(self.out, "{indent}}}");
                        } else {
                            emit_lazy_dyn_act(self, env, indent);
                        }
                    }
                }
            }
            HirExpr::LocalCall { local, args, span } => {
                let sp = span_expr(*span);
                let _ = writeln!(
                    self.out,
                    "{indent}if solver.depth > MAX_RECURSION_DEPTH {{ return Err(fast_depth_err({sp})); }}"
                );
                let mut arg_vars = Vec::with_capacity(args.len());
                for a in args {
                    arg_vars.push(self.emit_arg_expr(
                        a,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        indent,
                    ));
                }
                let Some(LocalVarRepr::FastValExpr(target_expr)) = env.bindings.get(local).cloned()
                else {
                    let _ = writeln!(
                        self.out,
                        "{indent}Err(fast_type_err({sp}, \"Local call target is not an operator\"))"
                    );
                    return;
                };
                let _ = writeln!(
                    self.out,
                    "{indent}match {target_expr} {{\n\
                     {indent}    FastVal::Callable(FastCallable::Op(_op)) => eval.dispatch_act_fast(solver, _op, &[{}], {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }}),\n\
                     {indent}    FastVal::Callable(FastCallable::Closure {{ id: _cid, captured: _cap }}) => eval.dispatch_closure_act(solver, _cid, _cap, &[{}], {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }}),\n\
                     {indent}    _ => Err(fast_type_err({sp}, \"Local call target is not an operator\")),\n\
                     {indent}}}",
                    arg_vars.join(", "),
                    arg_vars.join(", ")
                );
            }
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs,
                rhs,
                span,
            } => {
                let lvar = self.extract_compile_var_in_env(lhs, env);
                let rvar = self.extract_compile_var_in_env(rhs, env);
                let mut cands = Vec::with_capacity(2);
                if let Some((var, is_prime)) = lvar {
                    cands.push(EqBindSide::Static {
                        var,
                        is_prime,
                        val_expr: rhs,
                    });
                } else if let Some(var_opt_expr) = self.emit_dyn_assign_var_opt(lhs, env) {
                    cands.push(EqBindSide::Dyn {
                        var_opt_expr,
                        val_expr: rhs,
                    });
                }
                if let Some((var, is_prime)) = rvar {
                    cands.push(EqBindSide::Static {
                        var,
                        is_prime,
                        val_expr: lhs,
                    });
                } else if let Some(var_opt_expr) = self.emit_dyn_assign_var_opt(rhs, env) {
                    cands.push(EqBindSide::Dyn {
                        var_opt_expr,
                        val_expr: lhs,
                    });
                }
                self.emit_act_eq_chain(&cands, lhs, rhs, *span, env, cont_body, indent);
            }
            HirExpr::BinOp {
                op: BinOp::In,
                lhs,
                rhs,
                span,
            } => {
                let in_bind = if let Some((var, is_prime)) =
                    self.extract_compile_var_in_env(lhs, env)
                {
                    let init_match = if is_prime {
                        "!solver.is_init"
                    } else {
                        "solver.is_init"
                    };
                    Some((
                        format!("{indent}if {init_match} && !solver.is_bound({}) {{", var.0),
                        format!("VarId({})", var.0),
                    ))
                } else if let Some(ldyn) = self.emit_dyn_assign_var_opt(lhs, env) {
                    let dv = self.fresh_tmp("_idv");
                    let dip = self.fresh_tmp("_idip");
                    Some((
                        format!(
                            "{indent}if let Some(({dv}, {dip})) = {ldyn} && ({dip} != solver.is_init) && !solver.is_bound(usize::from({dv}.0)) {{"
                        ),
                        dv,
                    ))
                } else {
                    None
                };
                if let Some((cond_line, bind_code)) = in_bind {
                    let _ = writeln!(self.out, "{cond_line}");
                    let inner = format!("{indent}    ");
                    let sv = self.emit_aval_expr(
                        rhs,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        &inner,
                    );
                    let sp = span_expr(*span);
                    let elems = self.fresh_tmp("_in_el");
                    let all_ok = self.fresh_tmp("_in_ok");
                    let el_v = self.fresh_tmp("_iel");
                    let mk = self.fresh_tmp("_imk");
                    let kr = self.fresh_tmp("_ikr");
                    let _ = writeln!(
                        self.out,
                        "{inner}let {elems} = {sv}.enumerate_slice(ctx.shapes(), bump, {sp})?;"
                    );
                    let _ = writeln!(self.out, "{inner}let mut {all_ok} = true;");
                    let _ = writeln!(self.out, "{inner}for &{el_v} in {elems} {{");
                    let _ = writeln!(self.out, "{inner}    let {mk} = solver.mark();");
                    let _ = writeln!(self.out, "{inner}    solver.bind_var({bind_code}, {el_v});");
                    let _ = writeln!(self.out, "{inner}    let {kr} = {{ {cont_body} }};");
                    let _ = writeln!(self.out, "{inner}    solver.rollback({mk});");
                    let _ = writeln!(
                        self.out,
                        "{inner}    if !{kr}? {{ {all_ok} = false; break; }}"
                    );
                    let _ = writeln!(self.out, "{inner}}}");
                    let _ = writeln!(self.out, "{inner}Ok({all_ok})");
                    let _ = writeln!(self.out, "{indent}}} else {{");
                    let b = self.emit_bool_binop(
                        BinOp::In,
                        lhs,
                        rhs,
                        *span,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        &inner,
                    );
                    let _ = writeln!(
                        self.out,
                        "{inner}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
                    );
                    let _ = writeln!(self.out, "{indent}}}");
                } else {
                    let b = self.emit_bool_binop(
                        BinOp::In,
                        lhs,
                        rhs,
                        *span,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        indent,
                    );
                    let _ = writeln!(
                        self.out,
                        "{indent}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
                    );
                }
            }
            HirExpr::Unchanged(inner_e, span) => {
                let sp = span_expr(*span);
                let _ = writeln!(
                    self.out,
                    "{indent}if solver.is_init {{ return Err(fast_overflow_err({sp}, \"UNCHANGED is invalid inside Init\")); }}"
                );
                let mk = self.fresh_tmp("_umk");
                let ok = self.fresh_tmp("_uok");
                let res = self.fresh_tmp("_ur");
                let _ = writeln!(self.out, "{indent}let {mk} = solver.mark();");
                self.emit_act_unchanged(inner_e, *span, &ok, env, indent);
                let _ = writeln!(
                    self.out,
                    "{indent}let {res} = if {ok} {{ {cont_body} }} else {{ Ok(true) }};"
                );
                let _ = writeln!(self.out, "{indent}solver.rollback({mk});");
                let _ = writeln!(self.out, "{indent}{res}");
            }
            HirExpr::LocalVar { local, span } => {
                let sp = span_expr(*span);
                match env.bindings.get(local).cloned() {
                    Some(LocalVarRepr::FastValExpr(fv_expr)) => {
                        let _ = writeln!(self.out, "{indent}match {fv_expr} {{");
                        let _ = writeln!(
                            self.out,
                            "{indent}    FastVal::Thunk {{ id: _tid, captured: _tcap, memo: None, in_prime: false }} => eval.dispatch_thunk_act(solver, _tid, _tcap, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }}),"
                        );
                        let inner = format!("{indent}        ");
                        let _ = writeln!(self.out, "{indent}    _other => {{");
                        let ok = self.fresh_tmp("_lvok");
                        let _ = writeln!(
                            self.out,
                            "{inner}let _d = solver.depth; let (_sv, _ca) = solver.split_sv_cache();"
                        );
                        let _ = writeln!(
                            self.out,
                            "{inner}let {ok} = eval.resolve_fast_val(ctx, bump, _ca, _other, &_sv, false, {sp}, _d)?.as_bool({sp})?;"
                        );
                        let _ = writeln!(
                            self.out,
                            "{inner}if {ok} {{ {cont_body} }} else {{ Ok(true) }}"
                        );
                        let _ = writeln!(self.out, "{indent}    }}");
                        let _ = writeln!(self.out, "{indent}}}");
                    }
                    Some(LocalVarRepr::LazyHelper {
                        thunk_cid,
                        memo_guard_in_pure,
                        memo_guard_in_act,
                        memo_flag,
                        ..
                    }) if self.expr_may_bind_vars(expr, env) => {
                        let mc = Self::memo_cond_for_mode(
                            EvalMode::Action { in_prime: false },
                            &memo_guard_in_pure,
                            &memo_guard_in_act,
                            memo_flag.as_deref(),
                        );
                        self.mark_closure_used(thunk_cid);
                        if mc == "false" {
                            let cslice = self.emit_lazy_helper_capture_slice(
                                *local,
                                env,
                                EvalMode::Action { in_prime: false },
                                indent,
                            );
                            let _ = writeln!(
                                self.out,
                                "{indent}eval.dispatch_thunk_act(solver, {thunk_cid}, {cslice}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})"
                            );
                        } else {
                            let cond = if mc == "true" {
                                "solver.is_init".to_owned()
                            } else {
                                format!("solver.is_init || !({mc})")
                            };
                            let inner = format!("{indent}    ");
                            let _ = writeln!(self.out, "{indent}if {cond} {{");
                            let cslice = self.emit_lazy_helper_capture_slice(
                                *local,
                                env,
                                EvalMode::Action { in_prime: false },
                                &inner,
                            );
                            let _ = writeln!(
                                self.out,
                                "{inner}eval.dispatch_thunk_act(solver, {thunk_cid}, {cslice}, {sp}, &mut |solver| {{ let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump); {cont_body} }})"
                            );
                            let _ = writeln!(self.out, "{indent}}} else {{");
                            let b = self.emit_bool_expr(
                                expr,
                                env,
                                EvalMode::Action { in_prime: false },
                                "",
                                "solver.depth",
                                &inner,
                            );
                            let _ = writeln!(
                                self.out,
                                "{inner}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
                            );
                            let _ = writeln!(self.out, "{indent}}}");
                        }
                    }
                    _ => {
                        let b = self.emit_bool_expr(
                            expr,
                            env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            indent,
                        );
                        let _ = writeln!(
                            self.out,
                            "{indent}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
                        );
                    }
                }
            }
            _ => {
                let b = self.emit_bool_expr(
                    expr,
                    env,
                    EvalMode::Action { in_prime: false },
                    "",
                    "solver.depth",
                    indent,
                );
                let _ = writeln!(
                    self.out,
                    "{indent}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
                );
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_act_conj(
        &mut self,
        items: &'a [HirExpr],
        mut idx: usize,
        env: &mut LocalEnv,
        cont_body: &str,
        indent: &str,
    ) {
        if idx >= items.len() {
            let _ = writeln!(self.out, "{indent}{cont_body}");
            return;
        }

        let saved = env.clone();
        let mut emitted_mark: Option<String> = None;
        let fail_lbl = self.fresh_lbl("conj_fail");
        let conj_res = self.fresh_tmp("_cj");
        let mut need_block = false;
        let mut terminated = false;

        while idx < items.len() && self.is_straight_line_conj_item(&items[idx], env) {
            if !need_block {
                need_block = true;
                let mk = self.fresh_tmp("_cmk");
                let _ = writeln!(self.out, "{indent}let {mk} = solver.mark();");
                emitted_mark = Some(mk);
                let _ = writeln!(
                    self.out,
                    "{indent}let {conj_res}: EvalResult<bool> = {fail_lbl}: {{"
                );
            }
            let inner = format!("{indent}    ");
            let item = &items[idx];
            match item {
                HirExpr::Bool(true) => {}
                HirExpr::Bool(false) => {
                    let _ = writeln!(self.out, "{inner}break {fail_lbl} Ok(true);");
                    terminated = true;
                    break;
                }
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs,
                    rhs,
                    span,
                } if self.extract_compile_var_in_env(lhs, env).is_some()
                    || self.extract_compile_var_in_env(rhs, env).is_some() =>
                {
                    let (var, is_prime, val_expr) = match (
                        self.extract_compile_var_in_env(lhs, env),
                        self.extract_compile_var_in_env(rhs, env),
                    ) {
                        (Some((v, p)), _) => (v, p, rhs),
                        (None, Some((v, p))) => (v, p, lhs),
                        _ => unreachable!(),
                    };
                    let init_match = if is_prime {
                        "!solver.is_init"
                    } else {
                        "solver.is_init"
                    };
                    let _ = writeln!(
                        self.out,
                        "{inner}if {init_match} && !solver.is_bound({}) {{",
                        var.0
                    );
                    let vv = self.emit_aval_expr(
                        val_expr,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        &format!("{inner}    "),
                    );
                    let _ = writeln!(
                        self.out,
                        "{inner}    solver.bind_var(VarId({}), {vv});",
                        var.0
                    );
                    let _ = writeln!(self.out, "{inner}}} else {{");
                    let ok = self.emit_bool_binop(
                        BinOp::Eq,
                        lhs,
                        rhs,
                        *span,
                        env,
                        EvalMode::Action { in_prime: false },
                        "",
                        "solver.depth",
                        &format!("{inner}    "),
                    );
                    let _ = writeln!(
                        self.out,
                        "{inner}    if !{ok} {{ break {fail_lbl} Ok(true); }}"
                    );
                    let _ = writeln!(self.out, "{inner}}}");
                }
                HirExpr::Unchanged(uinner, span) => {
                    let sp = span_expr(*span);
                    let _ = writeln!(
                        self.out,
                        "{inner}if solver.is_init {{ return Err(fast_overflow_err({sp}, \"UNCHANGED is invalid inside Init\")); }}"
                    );
                    let uok = self.fresh_tmp("_uok");
                    self.emit_act_unchanged(uinner, *span, &uok, env, &inner);
                    let _ = writeln!(
                        self.out,
                        "{inner}if !{uok} {{ break {fail_lbl} Ok(true); }}"
                    );
                }
                _ => {
                    if let Some((true, k_lid, k_expr, f_expr, f_span)) =
                        match_in_domain_local_cond(item)
                        && let Some(fkey) = self.extract_func_key(f_expr)
                        && !matches!(fkey, PureFuncKey::PrimeStateVar(_))
                        && !env.func_entry_vals.contains_key(&(
                            fkey,
                            PrimeScope::ActionFalse,
                            k_lid,
                        ))
                    {
                        let k_v = self.emit_aval_expr(
                            k_expr,
                            env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            &inner,
                        );
                        let f_v = self.emit_aval_expr(
                            f_expr,
                            env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            &inner,
                        );
                        let fv = self.fresh_tmp("_fv");
                        let fsp = span_expr(f_span);
                        let _ = writeln!(
                            self.out,
                            "{inner}let Some({fv}) = {f_v}.get_opt({k_v}, ctx.shapes(), {fsp})? else {{ break {fail_lbl} Ok(true); }};"
                        );
                        env.bind_func_entry_val(fkey, PrimeScope::ActionFalse, k_lid, fv);
                    } else {
                        let ok = self.emit_bool_expr(
                            item,
                            env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            &inner,
                        );
                        let _ =
                            writeln!(self.out, "{inner}if !{ok} {{ break {fail_lbl} Ok(true); }}");
                    }
                }
            }
            idx += 1;
        }

        if need_block {
            let inner = format!("{indent}    ");
            if !terminated {
                if idx == items.len() {
                    let _ = writeln!(self.out, "{inner}{cont_body}");
                } else {
                    self.emit_act_conj(items, idx, env, cont_body, &inner);
                }
            }
            *env = saved;
            let _ = writeln!(self.out, "{indent}}};");
            if let Some(mk) = emitted_mark {
                let _ = writeln!(self.out, "{indent}solver.rollback({mk});");
            }
            let _ = writeln!(self.out, "{indent}{conj_res}");
            return;
        }

        if idx + 1 == items.len() {
            self.emit_act_expr_inner(&items[idx], env, cont_body, indent);
        } else {
            let sub_emitter_buf = std::mem::take(&mut self.out);
            self.emit_act_conj(items, idx + 1, &mut env.clone(), cont_body, "");
            let next_block = std::mem::replace(&mut self.out, sub_emitter_buf);
            if next_block.len() > 120
                || matches!(
                    items[idx],
                    HirExpr::Or(..)
                        | HirExpr::If { .. }
                        | HirExpr::Implies(..)
                        | HirExpr::Case { .. }
                        | HirExpr::BinOp {
                            op: BinOp::Eq | BinOp::In,
                            ..
                        }
                )
            {
                let kname = self.fresh_tmp("_kc");
                let cont_indent = format!("{indent}    ");
                let solver_lt = if self.in_enabled_act {
                    "'_, '_, '_, 'a"
                } else {
                    "'r, 'c, 's, 'a"
                };
                let _ = writeln!(
                    self.out,
                    "{indent}let mut {kname} = |solver: &mut FastActSolver<{solver_lt}>| -> EvalResult<bool> {{"
                );
                let _ = writeln!(
                    self.out,
                    "{cont_indent}let eval = solver.eval; let ctx = solver.ctx; let bump = solver.bump; let _ = (eval, ctx, bump);"
                );
                for line in next_block.lines() {
                    if line.is_empty() {
                        let _ = writeln!(self.out);
                    } else {
                        let _ = writeln!(self.out, "{cont_indent}{line}");
                    }
                }
                let _ = writeln!(self.out, "{indent}}};");
                self.emit_act_expr_inner(&items[idx], env, &format!("{kname}(solver)"), indent);
            } else {
                let cont_str = format!("let _ = &solver;\n{next_block}");
                self.emit_act_expr_inner(&items[idx], env, &cont_str, indent);
            }
        }
    }

    fn op_can_resolve_to_var_alias(&self, op: OpId) -> bool {
        self.has_op_var_alias
            && self
                .spec
                .ops
                .get(usize::from(op.0))
                .is_some_and(|d| d.params.is_empty() && !matches!(d.body, OpBody::Constant(_)))
    }

    fn may_resolve_to_dyn_assign_var(&self, expr: &HirExpr, env: &LocalEnv) -> bool {
        self.may_resolve_to_dyn_assign_var_inner(expr, env, 0)
    }

    fn may_resolve_to_dyn_assign_var_inner(
        &self,
        expr: &HirExpr,
        env: &LocalEnv,
        depth: usize,
    ) -> bool {
        if depth > 64 {
            return true;
        }
        match expr {
            HirExpr::OpCall { op, args, .. }
                if args.is_empty() && self.op_can_resolve_to_var_alias(*op) =>
            {
                true
            }
            HirExpr::LocalVar { local, .. } => match env.bindings.get(local) {
                Some(LocalVarRepr::FastValExpr(_)) => true,
                Some(LocalVarRepr::LazyHelper { body_ptr, .. }) => {
                    // SAFETY: `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let inner = unsafe { &**body_ptr };
                    self.may_resolve_to_dyn_assign_var_inner(inner, env, depth + 1)
                }
                _ => false,
            },
            HirExpr::Prime(inner, _) => {
                self.may_resolve_to_dyn_assign_var_inner(inner, env, depth + 1)
            }
            _ => false,
        }
    }

    fn is_straight_line_conj_item(&self, expr: &HirExpr, env: &LocalEnv) -> bool {
        match expr {
            HirExpr::Bool(_) | HirExpr::Unchanged(_, _) => true,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs,
                rhs,
                ..
            } => {
                !((self.extract_compile_var_in_env(lhs, env).is_some()
                    && self.extract_compile_var_in_env(rhs, env).is_some())
                    || self.may_resolve_to_dyn_assign_var(lhs, env)
                    || self.may_resolve_to_dyn_assign_var(rhs, env))
            }
            HirExpr::And(_, _)
            | HirExpr::Or(_, _)
            | HirExpr::Exists { .. }
            | HirExpr::If { .. }
            | HirExpr::Implies(..)
            | HirExpr::Case { .. }
            | HirExpr::Let { .. }
            | HirExpr::LocalCall { .. } => false,
            HirExpr::BinOp {
                op: BinOp::In, lhs, ..
            } => {
                self.extract_compile_var_in_env(lhs, env).is_none()
                    && !self.may_resolve_to_dyn_assign_var(lhs, env)
            }
            HirExpr::OpCall { op, args, .. } => {
                let idx = usize::from(op.0);
                !self.analysis.can_bind_fast_act[idx]
                    && !self.op_side_effect_or_overridable[idx]
                    && !self.analysis.op_has_cyclic_zero_ary_let[idx]
                    && !args.iter().any(|a| self.expr_may_bind_vars(a, env))
            }
            _ => !self.expr_may_bind_vars(expr, env),
        }
    }

    fn expr_may_bind_vars(&self, expr: &HirExpr, env: &LocalEnv) -> bool {
        self.expr_may_bind_vars_inner(expr, env, 0)
    }

    fn expr_may_bind_vars_inner(&self, expr: &HirExpr, env: &LocalEnv, depth: usize) -> bool {
        if depth > 64 {
            return true;
        }
        match expr {
            HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) | HirExpr::LocalCall { .. } => true,
            HirExpr::LocalVar { local, .. } => match env.bindings.get(local) {
                Some(LocalVarRepr::FastValExpr(_)) => true,
                Some(LocalVarRepr::LazyHelper { body_ptr, .. }) => {
                    // SAFETY: `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let inner = unsafe { &**body_ptr };
                    self.expr_may_bind_vars_inner(inner, env, depth + 1)
                }
                _ => false,
            },
            HirExpr::BinOp {
                op: BinOp::Eq | BinOp::In,
                lhs,
                rhs,
                ..
            } => {
                self.extract_compile_var_in_env(lhs, env).is_some()
                    || self.extract_compile_var_in_env(rhs, env).is_some()
                    || self.may_resolve_to_dyn_assign_var(lhs, env)
                    || self.may_resolve_to_dyn_assign_var(rhs, env)
            }
            HirExpr::OpCall { op, args, .. } => {
                let idx = usize::from(op.0);
                self.analysis.can_bind_fast_act[idx]
                    || self.op_side_effect_or_overridable[idx]
                    || self.analysis.op_has_cyclic_zero_ary_let[idx]
                    || args
                        .iter()
                        .any(|a| self.expr_may_bind_vars_inner(a, env, depth + 1))
            }
            HirExpr::And(items, _) | HirExpr::Or(items, _) => items
                .iter()
                .any(|x| self.expr_may_bind_vars_inner(x, env, depth + 1)),
            HirExpr::Exists { body, .. } => self.expr_may_bind_vars_inner(body, env, depth + 1),
            HirExpr::Let { defs, body, .. } => {
                let mut inner_env = env.clone();
                for d in defs {
                    if d.params.is_empty() {
                        inner_env.bind_lazy(
                            d.local,
                            LocalVarRepr::LazyHelper {
                                cell: String::new(),
                                helper_fn: String::new(),
                                captured_args: Vec::new(),
                                memo_guard_in_pure: String::new(),
                                memo_guard_in_act: String::new(),
                                memo_flag: None,
                                thunk_cid: 0,
                                body_ptr: std::ptr::from_ref::<HirExpr>(&d.body),
                                is_pure_total: false,
                            },
                        );
                    } else {
                        inner_env.bind_fastval(d.local, String::new());
                    }
                }
                self.expr_may_bind_vars_inner(body, &inner_env, depth + 1)
            }
            HirExpr::If {
                then_br, else_br, ..
            } => {
                self.expr_may_bind_vars_inner(then_br, env, depth + 1)
                    || self.expr_may_bind_vars_inner(else_br, env, depth + 1)
            }
            HirExpr::Implies(_, rhs, _) => self.expr_may_bind_vars_inner(rhs, env, depth + 1),
            HirExpr::Case { arms, other, .. } => {
                arms.iter()
                    .any(|(_, b)| self.expr_may_bind_vars_inner(b, env, depth + 1))
                    || other
                        .as_ref()
                        .is_some_and(|o| self.expr_may_bind_vars_inner(o, env, depth + 1))
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_act_exists_loop_body(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        env: &mut LocalEnv,
        cont_body: &str,
        elem_var: &str,
        extra_func_entry: Option<(PureFuncKey, PrimeScope, LocalId, String)>,
        inner: &str,
    ) {
        let b = &binders[idx];
        let mk = self.fresh_tmp("_emk");
        let kr = self.fresh_tmp("_ekr");
        let _ = writeln!(self.out, "{inner}let {mk} = solver.mark();");
        let saved = env.clone();
        self.emit_pattern_bind_local(&b.pattern, elem_var, b.span, env, inner);
        if let Some((fkey, scope, lid, vv)) = extra_func_entry {
            env.bind_func_entry_val(fkey, scope, lid, vv);
        }
        let _ = writeln!(self.out, "{inner}let {kr} = (|| -> EvalResult<bool> {{");
        self.emit_act_exists(
            binders,
            idx + 1,
            body,
            env,
            cont_body,
            &format!("{inner}    "),
        );
        *env = saved;
        let _ = writeln!(self.out, "{inner}}})();");
        let _ = writeln!(self.out, "{inner}solver.rollback({mk});");
        let _ = writeln!(self.out, "{inner}{kr}");
    }

    #[allow(clippy::too_many_lines)]
    fn emit_act_exists(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        env: &mut LocalEnv,
        cont_body: &str,
        indent: &str,
    ) {
        if idx == binders.len() {
            self.emit_act_expr_inner(body, env, cont_body, indent);
            return;
        }
        let b = &binders[idx];
        if let BinderPattern::Single(lid) = b.pattern
            && let HirExpr::BinOp {
                op: BinOp::Range,
                lhs,
                rhs,
                ..
            } = &*b.set
        {
            let lo = self.emit_int_expr(
                lhs,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let hi = self.emit_int_expr(
                rhs,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let keep_v = self.fresh_tmp("_exk");
            let nv = self.fresh_tmp("_en");
            let ev = self.fresh_tmp("_ee");
            let mk = self.fresh_tmp("_emk");
            let kr = self.fresh_tmp("_ekr");
            let _ = writeln!(self.out, "{indent}let mut {keep_v} = true;");
            let _ = writeln!(self.out, "{indent}for {nv} in {lo}..={hi} {{");
            let inner = format!("{indent}    ");
            let _ = writeln!(self.out, "{inner}let {ev} = eistla_ir::AVal::int({nv});");
            let _ = writeln!(self.out, "{inner}let {mk} = solver.mark();");
            let saved = env.clone();
            env.bind_aval(lid, ev);
            let _ = writeln!(self.out, "{inner}let {kr} = (|| -> EvalResult<bool> {{");
            self.emit_act_exists(
                binders,
                idx + 1,
                body,
                env,
                cont_body,
                &format!("{inner}    "),
            );
            *env = saved;
            let _ = writeln!(self.out, "{inner}}})();");
            let _ = writeln!(self.out, "{inner}solver.rollback({mk});");
            let _ = writeln!(self.out, "{inner}if !{kr}? {{ {keep_v} = false; break; }}");
            let _ = writeln!(self.out, "{indent}}}");
            let _ = writeln!(self.out, "{indent}Ok({keep_v})");
            return;
        } else if let BinderPattern::Single(lid) = b.pattern
            && let HirExpr::Domain(f_expr, _) = &*b.set
        {
            let f_v = self.emit_aval_expr(
                f_expr,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let sp = span_expr(b.span);
            let kv = self.fresh_tmp("_edk");
            let vv = self.fresh_tmp("_edv");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_entry(ctx.shapes(), {sp}, |{kv}, {vv}| {{"
            );
            let inner = format!("{indent}    ");
            let extra = self
                .extract_func_key(f_expr)
                .filter(|&fkey| !pure_func_key_uses_local(fkey, lid))
                .and_then(|fkey| {
                    eval_mode_prime_scope(EvalMode::Action { in_prime: false })
                        .map(|scope| (fkey, scope, lid, vv))
                });
            self.emit_act_exists_loop_body(binders, idx, body, env, cont_body, &kv, extra, &inner);
            let _ = writeln!(self.out, "{indent}}})");
            return;
        } else if let BinderPattern::Single(_) = b.pattern
            && let HirExpr::BinOp {
                op: BinOp::Union,
                lhs,
                rhs,
                ..
            } = &*b.set
            && let (HirExpr::Domain(f_expr, f_sp), HirExpr::Domain(g_expr, g_sp)) = (&**lhs, &**rhs)
        {
            let f_v = self.emit_aval_expr(
                f_expr,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let g_v = self.emit_aval_expr(
                g_expr,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let ee_v = self.fresh_tmp("_edu");
            let _ = writeln!(
                self.out,
                "{indent}{f_v}.for_each_domain_union_key({g_v}, ctx.shapes(), {}, {}, |{ee_v}| {{",
                span_expr(*f_sp),
                span_expr(*g_sp)
            );
            let inner = format!("{indent}    ");
            self.emit_act_exists_loop_body(binders, idx, body, env, cont_body, &ee_v, None, &inner);
            let _ = writeln!(self.out, "{indent}}})");
            return;
        } else if let HirExpr::Subset(base_expr, _) = &*b.set {
            let base_v = self.emit_aval_expr(
                base_expr,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let sp = span_expr(b.span);
            let ee_v = self.fresh_tmp("_ese");
            let _ = writeln!(
                self.out,
                "{indent}{base_v}.for_each_subset_fast(ctx.shapes(), bump, {sp}, |{ee_v}| {{"
            );
            let inner = format!("{indent}    ");
            self.emit_act_exists_loop_body(binders, idx, body, env, cont_body, &ee_v, None, &inner);
            let _ = writeln!(self.out, "{indent}}})");
            return;
        }
        let set_v = self.emit_aval_expr(
            &b.set,
            env,
            EvalMode::Action { in_prime: false },
            "",
            "solver.depth",
            indent,
        );
        let sp = span_expr(b.span);
        let ee_v = self.fresh_tmp("_ee");
        let _ = writeln!(
            self.out,
            "{indent}{set_v}.for_each_elem(ctx.shapes(), bump, {sp}, |{ee_v}| {{"
        );
        let inner = format!("{indent}    ");
        self.emit_act_exists_loop_body(binders, idx, body, env, cont_body, &ee_v, None, &inner);
        let _ = writeln!(self.out, "{indent}}})");
    }

    fn emit_unchanged_ops_precheck(&mut self, expr: &HirExpr, env: &LocalEnv, indent: &str) {
        let mut check_ops = Vec::new();
        collect_unchanged_0ary_ops_in_env(expr, env, &mut check_ops);
        for (oid, osp) in check_ops {
            let _ = writeln!(
                self.out,
                "{indent}eval.check_unchanged_op_no_prime_dyn(ctx, OpId({}), {}, solver.depth)?;",
                oid.0,
                span_expr(osp)
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_act_unchanged(
        &mut self,
        expr: &'a HirExpr,
        span: Span,
        out_ok: &str,
        env: &mut LocalEnv,
        indent: &str,
    ) {
        if let Some(psp) = find_static_nested_prime_in_env(expr, env) {
            let _ = writeln!(
                self.out,
                "{indent}let {out_ok} = if true {{ return Err(fast_overflow_err({}, \"Nested prime (`''`) is invalid\")); }} else {{ false }};",
                span_expr(psp)
            );
            return;
        }
        let mut flat = Vec::new();
        let mut checked_ops = Vec::new();
        let mut visiting = HashSet::new();
        if self.collect_static_unchanged_vars(
            expr,
            env,
            &mut flat,
            &mut checked_ops,
            &mut visiting,
            0,
        ) {
            let _ = writeln!(self.out, "{indent}let mut {out_ok} = true;");
            let vars_slice = flat
                .iter()
                .map(|vid| format!("VarId({})", vid.0))
                .collect::<Vec<_>>()
                .join(", ");
            if checked_ops.is_empty() {
                if !flat.is_empty() {
                    let _ = writeln!(
                        self.out,
                        "{indent}if !solver.unchanged_vars(&[{vars_slice}]) {{ {out_ok} = false; }}"
                    );
                }
            } else {
                let cond = checked_ops
                    .iter()
                    .map(|oid| format!("ctx.resolve_op(OpId({0})) == OpId({0})", oid.0))
                    .collect::<Vec<_>>()
                    .join(" && ");
                let _ = writeln!(self.out, "{indent}if {cond} {{");
                if !flat.is_empty() {
                    let _ = writeln!(
                        self.out,
                        "{indent}    if !solver.unchanged_vars(&[{vars_slice}]) {{ {out_ok} = false; }}"
                    );
                }
                let _ = writeln!(self.out, "{indent}}} else {{");
                match expr {
                    HirExpr::OpCall { op, args, span } if args.is_empty() => {
                        let _ = writeln!(
                            self.out,
                            "{indent}    {out_ok} = eval.apply_unchanged_op_dyn(solver, OpId({}), {})?;",
                            op.0,
                            span_expr(*span)
                        );
                    }
                    HirExpr::Tuple(items, tsp) => {
                        let inner = format!("{indent}    ");
                        self.emit_unchanged_ops_precheck(expr, env, &inner);
                        self.emit_act_unchanged_tuple(items, *tsp, out_ok, env, &inner);
                    }
                    _ => {
                        let inner = format!("{indent}    ");
                        self.emit_unchanged_ops_precheck(expr, env, &inner);
                        let cur = self.emit_aval_expr(
                            expr,
                            env,
                            EvalMode::Action { in_prime: false },
                            "",
                            "solver.depth",
                            &inner,
                        );
                        let nxt = self.emit_aval_expr(
                            expr,
                            env,
                            EvalMode::Action { in_prime: true },
                            "",
                            "solver.depth",
                            &inner,
                        );
                        let sp = span_expr(span);
                        let _ = writeln!(
                            self.out,
                            "{inner}{out_ok} = {cur}.tla_eq({nxt}, ctx.shapes(), {sp})?;"
                        );
                    }
                }
                let _ = writeln!(self.out, "{indent}}}");
            }
            return;
        }
        match expr {
            HirExpr::Tuple(items, tsp) => {
                self.emit_unchanged_ops_precheck(expr, env, indent);
                let _ = writeln!(self.out, "{indent}let mut {out_ok} = true;");
                self.emit_act_unchanged_tuple(items, *tsp, out_ok, env, indent);
            }
            HirExpr::OpCall { op, args, span } if args.is_empty() => {
                let _ = writeln!(
                    self.out,
                    "{indent}let {out_ok} = eval.apply_unchanged_op_dyn(solver, OpId({}), {})?;",
                    op.0,
                    span_expr(*span)
                );
            }
            _ => {
                self.emit_unchanged_ops_precheck(expr, env, indent);
                let cur = self.emit_aval_expr(
                    expr,
                    env,
                    EvalMode::Action { in_prime: false },
                    "",
                    "solver.depth",
                    indent,
                );
                let nxt = self.emit_aval_expr(
                    expr,
                    env,
                    EvalMode::Action { in_prime: true },
                    "",
                    "solver.depth",
                    indent,
                );
                let sp = span_expr(span);
                let _ = writeln!(
                    self.out,
                    "{indent}let {out_ok} = {cur}.tla_eq({nxt}, ctx.shapes(), {sp})?;"
                );
            }
        }
    }

    fn emit_act_unchanged_tuple(
        &mut self,
        items: &'a [HirExpr],
        fallback_span: Span,
        out_ok: &str,
        env: &mut LocalEnv,
        indent: &str,
    ) {
        for it in items {
            let sub_ok = self.fresh_tmp("_uok");
            let _ = writeln!(self.out, "{indent}if {out_ok} {{");
            let inner = format!("{indent}    ");
            self.emit_act_unchanged(it, it.span().unwrap_or(fallback_span), &sub_ok, env, &inner);
            let _ = writeln!(self.out, "{inner}if !{sub_ok} {{ {out_ok} = false; }}");
            let _ = writeln!(self.out, "{indent}}}");
        }
    }

    fn extract_compile_var_in_env(&self, expr: &HirExpr, env: &LocalEnv) -> Option<(VarId, bool)> {
        self.extract_compile_var_in_env_inner(expr, env, 0)
    }

    fn extract_compile_var_in_env_inner(
        &self,
        expr: &HirExpr,
        env: &LocalEnv,
        depth: usize,
    ) -> Option<(VarId, bool)> {
        if depth > 64 {
            return None;
        }
        match expr {
            HirExpr::StateVar { var, .. } => Some((*var, false)),
            HirExpr::OpCall { op, args, .. }
                if args.is_empty() && !self.op_side_effect_or_overridable[usize::from(op.0)] =>
            {
                let OpBody::Expr(inner) = &self.spec.op(*op).body else {
                    return None;
                };
                self.extract_compile_var_in_env_inner(inner, &LocalEnv::new(), depth + 1)
            }
            HirExpr::LocalVar { local, .. } => {
                let Some(LocalVarRepr::LazyHelper { body_ptr, .. }) = env.bindings.get(local)
                else {
                    return None;
                };
                // SAFETY: every `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                let inner = unsafe { &**body_ptr };
                self.extract_compile_var_in_env_inner(inner, env, depth + 1)
            }
            HirExpr::Prime(inner, _) => {
                match self.extract_compile_var_in_env_inner(inner, env, depth + 1) {
                    Some((v, false)) => Some((v, true)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn emit_dyn_assign_var_opt(&self, expr: &HirExpr, env: &LocalEnv) -> Option<String> {
        self.emit_dyn_assign_var_opt_inner(expr, env, false, 0)
    }

    fn emit_dyn_assign_var_opt_inner(
        &self,
        expr: &HirExpr,
        env: &LocalEnv,
        outer_prime: bool,
        depth: usize,
    ) -> Option<String> {
        if depth > 64 {
            return None;
        }
        match expr {
            HirExpr::Prime(inner, _) => {
                if outer_prime {
                    None
                } else {
                    self.emit_dyn_assign_var_opt_inner(inner, env, true, depth + 1)
                }
            }
            HirExpr::OpCall { op, args, .. }
                if args.is_empty() && self.op_can_resolve_to_var_alias(*op) =>
            {
                let body = if outer_prime {
                    format!(
                        "solver.eval.fast_op_var(solver.ctx, OpId({}), 0).and_then(|(_v, _ip)| if !_ip {{ Some((_v, true)) }} else {{ None }})",
                        op.0
                    )
                } else {
                    format!("solver.eval.fast_op_var(solver.ctx, OpId({}), 0)", op.0)
                };
                Some(body)
            }
            HirExpr::LocalVar { local, .. } => match env.bindings.get(local) {
                Some(LocalVarRepr::FastValExpr(fv_expr)) => {
                    let body = if outer_prime {
                        format!(
                            "match {fv_expr} {{ FastVal::Thunk {{ id: _tid, captured: _tcap, in_prime: false, .. }} => solver.eval.fast_thunk_var(_tid, _tcap, 0).and_then(|(_v, _ip)| if !_ip {{ Some((_v, true)) }} else {{ None }}), _ => None }}"
                        )
                    } else {
                        format!(
                            "match {fv_expr} {{ FastVal::Thunk {{ id: _tid, captured: _tcap, in_prime: _tip, .. }} => solver.eval.fast_thunk_var(_tid, _tcap, 0).and_then(|(_v, _ip)| if _tip && _ip {{ None }} else {{ Some((_v, _tip || _ip)) }}), _ => None }}"
                        )
                    };
                    Some(body)
                }
                Some(LocalVarRepr::LazyHelper { body_ptr, .. }) => {
                    // SAFETY: every `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let inner = unsafe { &**body_ptr };
                    self.emit_dyn_assign_var_opt_inner(inner, env, outer_prime, depth + 1)
                }
                _ => None,
            },
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_act_eq_chain(
        &mut self,
        cands: &[EqBindSide<'a>],
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        env: &mut LocalEnv,
        cont_body: &str,
        indent: &str,
    ) {
        let Some((head, tail)) = cands.split_first() else {
            let b = self.emit_bool_binop(
                BinOp::Eq,
                lhs,
                rhs,
                span,
                env,
                EvalMode::Action { in_prime: false },
                "",
                "solver.depth",
                indent,
            );
            let _ = writeln!(
                self.out,
                "{indent}if {b} {{ {cont_body} }} else {{ Ok(true) }}"
            );
            return;
        };
        let inner = format!("{indent}    ");
        let (val_expr, bind_code) = match head {
            EqBindSide::Static {
                var,
                is_prime,
                val_expr,
            } => {
                let init_match = if *is_prime {
                    "!solver.is_init"
                } else {
                    "solver.is_init"
                };
                let _ = writeln!(
                    self.out,
                    "{indent}if {init_match} && !solver.is_bound({}) {{",
                    var.0
                );
                (*val_expr, format!("VarId({})", var.0))
            }
            EqBindSide::Dyn {
                var_opt_expr,
                val_expr,
            } => {
                let dv = self.fresh_tmp("_dv");
                let dip = self.fresh_tmp("_dip");
                let _ = writeln!(
                    self.out,
                    "{indent}if let Some(({dv}, {dip})) = {var_opt_expr} && ({dip} != solver.is_init) && !solver.is_bound(usize::from({dv}.0)) {{"
                );
                (*val_expr, dv)
            }
        };
        let vv = self.emit_aval_expr(
            val_expr,
            env,
            EvalMode::Action { in_prime: false },
            "",
            "solver.depth",
            &inner,
        );
        let mk = self.fresh_tmp("_eqmk");
        let res = self.fresh_tmp("_eqr");
        let _ = writeln!(self.out, "{inner}let {mk} = solver.mark();");
        let _ = writeln!(self.out, "{inner}solver.bind_var({bind_code}, {vv});");
        let _ = writeln!(self.out, "{inner}let {res} = {{ {cont_body} }};");
        let _ = writeln!(self.out, "{inner}solver.rollback({mk});");
        let _ = writeln!(self.out, "{inner}{res}");
        let _ = writeln!(self.out, "{indent}}} else {{");
        self.emit_act_eq_chain(tail, lhs, rhs, span, env, cont_body, &inner);
        let _ = writeln!(self.out, "{indent}}}");
    }

    fn collect_static_unchanged_vars(
        &self,
        expr: &HirExpr,
        env: &LocalEnv,
        out: &mut Vec<VarId>,
        checked_ops: &mut Vec<OpId>,
        visiting: &mut HashSet<OpId>,
        depth: usize,
    ) -> bool {
        if depth > 64 {
            return false;
        }
        match expr {
            HirExpr::StateVar { var, .. } => {
                out.push(*var);
                true
            }
            HirExpr::LocalVar { local, .. } => {
                if let Some(LocalVarRepr::LazyHelper { body_ptr, .. }) = env.bindings.get(local) {
                    // SAFETY: every `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let inner = unsafe { &**body_ptr };
                    self.collect_static_unchanged_vars(
                        inner,
                        env,
                        out,
                        checked_ops,
                        visiting,
                        depth + 1,
                    )
                } else {
                    false
                }
            }
            HirExpr::Tuple(items, _) => items.iter().all(|it| {
                self.collect_static_unchanged_vars(it, env, out, checked_ops, visiting, depth + 1)
            }),
            HirExpr::OpCall { op, args, .. } if args.is_empty() => {
                if !visiting.insert(*op) {
                    return false;
                }
                let def = self.spec.op(*op);
                if def.overridable && !checked_ops.contains(op) {
                    checked_ops.push(*op);
                }
                let empty_env = LocalEnv::new();
                let ok = if let OpBody::Expr(inner) = &def.body {
                    self.collect_static_unchanged_vars(
                        inner,
                        &empty_env,
                        out,
                        checked_ops,
                        visiting,
                        depth + 1,
                    )
                } else {
                    false
                };
                visiting.remove(op);
                ok
            }
            _ => false,
        }
    }

    fn emit_act_or_label(&mut self, item: &'a HirExpr, indent: &str) {
        if let Some(op_id) = static_action_op_id(item) {
            let _ = writeln!(
                self.out,
                "{indent}if !solver.is_init && solver.cur_action.is_none() {{ solver.cur_action = fast_op_name_span(ctx.resolve_op(OpId({}))); }}",
                op_id.0
            );
        }
    }

    fn analyze_let_memo_safety(&self, expr: &HirExpr, env: Option<&LocalEnv>) -> (bool, Vec<OpId>) {
        let mut has_prime = false;
        let mut overridable = Vec::new();
        let mut seen = HashSet::new();
        let mut visited_ops = HashSet::new();
        let mut inner_lets = HashSet::new();
        self.scan_let_safety(
            expr,
            env,
            &mut inner_lets,
            &mut has_prime,
            &mut overridable,
            &mut seen,
            &mut visited_ops,
        );
        (has_prime, overridable)
    }

    fn local_call_is_prime_unsafe(
        &self,
        local: LocalId,
        env: Option<&LocalEnv>,
        inner_lets: &HashSet<LocalId>,
    ) -> bool {
        if inner_lets.contains(&local) {
            return false;
        }
        let Some(e) = env else {
            return true;
        };
        if let Some(&cid) = e.closure_cids.get(&local) {
            self.closure_is_prime_unsafe(cid)
        } else {
            !matches!(e.bindings.get(&local), Some(LocalVarRepr::FastValExpr(_)))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_let_safety(
        &self,
        expr: &HirExpr,
        env: Option<&LocalEnv>,
        inner_lets: &mut HashSet<LocalId>,
        has_prime: &mut bool,
        overridable: &mut Vec<OpId>,
        seen: &mut HashSet<OpId>,
        visited_ops: &mut HashSet<OpId>,
    ) {
        if *has_prime {
            return;
        }
        match expr {
            HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) | HirExpr::Enabled(_, _) => {
                *has_prime = true;
                return;
            }
            HirExpr::LocalCall { local, .. }
                if self.local_call_is_prime_unsafe(*local, env, inner_lets) =>
            {
                *has_prime = true;
                return;
            }
            HirExpr::LocalVar { local, .. }
                if env
                    .and_then(|e| e.closure_cids.get(local))
                    .is_some_and(|&cid| self.closure_is_prime_unsafe(cid)) =>
            {
                *has_prime = true;
                return;
            }
            HirExpr::Let { defs, body, .. } => {
                let inserted: Vec<LocalId> = defs
                    .iter()
                    .filter(|d| !d.params.is_empty() && inner_lets.insert(d.local))
                    .map(|d| d.local)
                    .collect();
                for d in defs {
                    self.scan_let_safety(
                        &d.body,
                        env,
                        inner_lets,
                        has_prime,
                        overridable,
                        seen,
                        visited_ops,
                    );
                }
                self.scan_let_safety(
                    body,
                    env,
                    inner_lets,
                    has_prime,
                    overridable,
                    seen,
                    visited_ops,
                );
                for lid in inserted {
                    inner_lets.remove(&lid);
                }
                return;
            }
            HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
                let def = self.spec.op(*op);
                if def.level > OpLevel::State {
                    *has_prime = true;
                    return;
                }
                if def.overridable {
                    if seen.insert(*op) {
                        overridable.push(*op);
                    }
                } else if visited_ops.insert(*op)
                    && let OpBody::Expr(inner) = &def.body
                {
                    let mut op_inner_lets = HashSet::new();
                    self.scan_let_safety(
                        inner,
                        None,
                        &mut op_inner_lets,
                        has_prime,
                        overridable,
                        seen,
                        visited_ops,
                    );
                    if *has_prime {
                        return;
                    }
                }
            }
            _ => {}
        }
        visit_expr_children(expr, &mut |c| {
            self.scan_let_safety(
                c,
                env,
                inner_lets,
                has_prime,
                overridable,
                seen,
                visited_ops,
            );
        });
    }

    fn closure_is_prime_unsafe(&self, cid: usize) -> bool {
        let mut visited = HashSet::new();
        let mut worklist = vec![cid];
        while let Some(cur_id) = worklist.pop() {
            if !visited.insert(cur_id) {
                continue;
            }
            let c = &self.closures[cur_id];
            if !c.captured.is_empty() {
                return true;
            }
            let mut allowed = HashSet::new();
            if let Some(sl) = c.self_local {
                allowed.insert(sl);
            }
            for &(sid, sib_cid) in &c.sibling_closures {
                allowed.insert(sid);
                if !visited.contains(&sib_cid) {
                    worklist.push(sib_cid);
                }
            }
            let mut has_prime = false;
            let mut overridable = Vec::new();
            let mut seen = HashSet::new();
            let mut visited_ops = HashSet::new();
            self.scan_let_safety(
                c.body,
                None,
                &mut allowed,
                &mut has_prime,
                &mut overridable,
                &mut seen,
                &mut visited_ops,
            );
            if has_prime || !overridable.is_empty() {
                return true;
            }
        }
        false
    }

    fn fastval_memo_safe_expr(&self, expr_str: &str, mode: EvalMode) -> String {
        let ctx_expr = match mode {
            EvalMode::Pure { .. } => "ctx",
            EvalMode::Action { .. } => "solver.ctx",
        };
        let unsafe_cids: Vec<String> = (0..self.closures.len())
            .filter(|&cid| self.closure_is_prime_unsafe(cid))
            .map(|cid| cid.to_string())
            .collect();
        if unsafe_cids.is_empty() {
            format!(
                "match {expr_str} {{ FastVal::Thunk {{ memo: None, .. }} => false, FastVal::Callable(FastCallable::Op(_moid)) => {ctx_expr}.can_memo_arg(_moid, false), _ => true }}"
            )
        } else {
            let pat = unsafe_cids.join(" | ");
            format!(
                "match {expr_str} {{ FastVal::Thunk {{ memo: None, .. }} => false, FastVal::Callable(FastCallable::Op(_moid)) => {ctx_expr}.can_memo_arg(_moid, false), FastVal::Callable(FastCallable::Closure {{ id: {pat}, .. }}) => false, _ => true }}"
            )
        }
    }

    // -----------------------------------------------------------------------
    // Compiled []P and [][A]_v Property Evaluators
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_lines)]
    fn emit_box_compiled_props(&mut self) {
        let sname = self.struct_name;
        for op in &self.spec.ops {
            if !op.params.is_empty() {
                continue;
            }
            let OpBody::Expr(body) = &op.body else {
                continue;
            };
            let mut act_nodes = Vec::new();
            let mut inv_nodes = Vec::new();
            eistla_ir::collect_op_box_nodes(body, &mut act_nodes, &mut inv_nodes);
            for (sub_idx, node) in act_nodes.iter().enumerate() {
                if let HirExpr::BoxAction { action, .. } = node
                    && !expr_contains_temporal(action)
                    && !crate::opt::expr_has_cyclic_zero_ary_let(action)
                    && let Ok(sub_u16) = u16::try_from(sub_idx)
                {
                    let fname = format!("fast_box_act_{}_{}", op.id.0, sub_u16);
                    let bucket = Self::cgu_bucket(usize::from(op.id.0) + sub_idx);
                    self.with_cgu_bucket(bucket, |this| {
                        let _ = writeln!(
                            this.out,
                            "\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                        );
                        let _ = writeln!(this.out, "pub(super) fn {fname}<'a>(");
                        let _ = writeln!(this.out, "    eval: &{sname},");
                        let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
                        let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
                        let _ = writeln!(
                            this.out,
                            "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
                        );
                        let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
                        let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");
                        let _ =
                            writeln!(this.out, "    let _ = (eval, ctx, bump, &mut cache, sv);");
                        let mut env = LocalEnv::new();
                        let res_v = this.emit_aval_expr(
                            action,
                            &mut env,
                            EvalMode::Pure {
                                sv: "sv",
                                in_prime: "false",
                            },
                            "cache.as_deref_mut()",
                            "0usize",
                            "    ",
                        );
                        let _ = writeln!(this.out, "    Ok({res_v})");
                        let _ = writeln!(this.out, "}}");
                    });
                    self.box_action_targets.push((
                        op.id.0,
                        sub_u16,
                        format!("cgu_{bucket}::{fname}"),
                    ));
                }
            }
            for (sub_idx, node) in inv_nodes.iter().enumerate() {
                if let HirExpr::Always(inner, _) = node
                    && !expr_contains_temporal(inner)
                    && !crate::opt::expr_has_cyclic_zero_ary_let(inner)
                    && let Ok(sub_u16) = u16::try_from(sub_idx)
                {
                    let fname = format!("fast_box_inv_{}_{}", op.id.0, sub_u16);
                    let bucket = Self::cgu_bucket(usize::from(op.id.0) + sub_idx);
                    self.with_cgu_bucket(bucket, |this| {
                        let _ = writeln!(
                            this.out,
                            "\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                        );
                        let _ = writeln!(this.out, "pub(super) fn {fname}<'a>(");
                        let _ = writeln!(this.out, "    eval: &{sname},");
                        let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
                        let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
                        let _ = writeln!(
                            this.out,
                            "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
                        );
                        let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
                        let _ = writeln!(this.out, ") -> EvalResult<eistla_ir::AVal<'a>> {{");
                        let _ =
                            writeln!(this.out, "    let _ = (eval, ctx, bump, &mut cache, sv);");
                        let mut env = LocalEnv::new();
                        let res_v = this.emit_aval_expr(
                            inner,
                            &mut env,
                            EvalMode::Pure {
                                sv: "sv",
                                in_prime: "false",
                            },
                            "cache.as_deref_mut()",
                            "0usize",
                            "    ",
                        );
                        let _ = writeln!(this.out, "    Ok({res_v})");
                        let _ = writeln!(this.out, "}}");
                    });
                    self.box_inv_targets
                        .push((op.id.0, sub_u16, format!("cgu_{bucket}::{fname}")));
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn emit_dispatch_op_chunks(&mut self) {
        let sname = self.struct_name;
        let mut by_chunk: BTreeMap<usize, Vec<&OpDef>> = BTreeMap::new();
        for op in &self.spec.ops {
            if !self.has_compiled_fast_op(op) {
                continue;
            }
            let chunk_id = usize::from(op.id.0 >> 6);
            by_chunk.entry(chunk_id).or_default().push(op);
        }
        for (chunk_id, ops) in by_chunk {
            let bucket = Self::cgu_bucket(chunk_id);
            self.with_cgu_bucket(bucket, |this| {
                let _ = writeln!(
                    this.out,
                    "#[inline(never)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]"
                );
                let _ = writeln!(this.out, "pub(super) fn dispatch_op_chunk_{chunk_id}<'a>(");
                let _ = writeln!(this.out, "    eval: &{sname},");
                let _ = writeln!(this.out, "    ctx: &'a eistla_runtime::FastEvalCtx<'_>,");
                let _ = writeln!(this.out, "    bump: &'a eistla_ir::Bump,");
                let _ = writeln!(
                    this.out,
                    "    mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,"
                );
                let _ = writeln!(this.out, "    resolved: OpId,");
                let _ = writeln!(this.out, "    sv: &FastStateView<'_, 'a>,");
                let _ = writeln!(this.out, "    in_prime: bool,");
                let _ = writeln!(this.out, "    args: &[FastVal<'a>],");
                let _ = writeln!(this.out, "    span: Span,");
                let _ = writeln!(this.out, "    depth: usize,");
                let _ = writeln!(this.out, ") -> Option<EvalResult<eistla_ir::AVal<'a>>> {{");
                let _ = writeln!(this.out, "    match resolved.0 {{");
                for op in ops {
                    let fname = Self::fn_path_op(op);
                    let n = op.params.len();
                    let first_order = op.params.iter().all(|p| p.arity == 0);
                    let op_name = escape_rust_str(&op.name);
                    let _ = writeln!(this.out, "        {} => {{", op.id.0);
                    let _ = writeln!(
                        this.out,
                        "            if args.len() != {n} {{ return Some(Err(fast_type_err(span, \"Operator `{op_name}` arity mismatch\"))); }}"
                    );
                    if first_order && n > 0 {
                        for i in 0..n {
                            let _ = writeln!(
                                this.out,
                                "            let _fo_{i} = match args[{i}] {{ FastVal::Val(v) => v, _ => match eval.resolve_fast_val(ctx, bump, cache.as_deref_mut(), args[{i}], sv, in_prime, span, depth) {{ Ok(v) => v, Err(e) => return Some(Err(e)) }} }};"
                            );
                        }
                        let _ = write!(
                            this.out,
                            "            Some(fast_frame({fname}(eval, ctx, bump, cache, sv, in_prime, "
                        );
                        for i in 0..n {
                            let _ = write!(this.out, "_fo_{i}, ");
                        }
                    } else {
                        let _ = write!(
                            this.out,
                            "            Some(fast_frame({fname}(eval, ctx, bump, cache, sv, in_prime, "
                        );
                        for i in 0..n {
                            let _ = write!(this.out, "args[{i}], ");
                        }
                    }
                    let _ = writeln!(this.out, "span, depth + 1), \"{op_name}\", span))");
                    let _ = writeln!(this.out, "        }}");
                }
                let _ = writeln!(this.out, "        _ => None,");
                let _ = writeln!(this.out, "    }}");
                let _ = writeln!(this.out, "}}");
            });
        }
    }

    // -----------------------------------------------------------------------
    // Dispatch methods & `impl FastSpecEvaluator`
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_lines)]
    fn emit_dispatch_and_trait(&mut self) {
        let sname = self.struct_name;
        let (c0, c1, c2) = self.analysis.memo_counts;

        let _ = writeln!(
            self.out,
            "\n#[allow(dead_code)]\n#[inline]\nfn fast_op_name_span(op: OpId) -> Option<(&'static str, Span)> {{"
        );
        let _ = writeln!(self.out, "    match op.0 {{");
        for op in &self.spec.ops {
            if op.level == OpLevel::Action {
                let esc = escape_rust_str(&op.name);
                let _ = writeln!(
                    self.out,
                    "        {} => Some((\"{esc}\", {})),",
                    op.id.0,
                    span_expr(op.span)
                );
            }
        }
        let _ = writeln!(self.out, "        _ => None,");
        let _ = writeln!(self.out, "    }}");
        let _ = writeln!(self.out, "}}");

        let mut chunks: Vec<usize> = self
            .spec
            .ops
            .iter()
            .filter(|op| self.has_compiled_fast_op(op))
            .map(|op| usize::from(op.id.0 >> 6))
            .collect();
        chunks.sort_unstable();
        chunks.dedup();

        let _ = writeln!(
            self.out,
            r"
impl {sname} {{
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, dead_code)]
    fn dispatch_override_0<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        self.dispatch_op_fast(ctx, bump, cache, op, sv, in_prime, &[], span, depth)
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, dead_code)]
    fn dispatch_override_1<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        a0: eistla_ir::AVal<'a>,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        self.dispatch_op_fast(
            ctx,
            bump,
            cache,
            op,
            sv,
            in_prime,
            &[FastVal::Val(a0)],
            span,
            depth,
        )
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, dead_code)]
    fn dispatch_override_2<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        a0: eistla_ir::AVal<'a>,
        a1: eistla_ir::AVal<'a>,
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        self.dispatch_op_fast(
            ctx,
            bump,
            cache,
            op,
            sv,
            in_prime,
            &[FastVal::Val(a0), FastVal::Val(a1)],
            span,
            depth,
        )
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_mut)]
    fn dispatch_op_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sv: &FastStateView<'_, 'a>,
        in_prime: bool,
        args: &[FastVal<'a>],
        span: Span,
        depth: usize,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        if depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        let resolved = ctx.resolve_op(op);
        let skip_compiled_for_thunk = args.iter().any(|a| matches!(a, FastVal::Thunk {{ .. }}))
            && self
                .spec
                .ops
                .get(usize::from(resolved.0))
                .is_some_and(|d| d.params.iter().all(|p| p.arity == 0));
        let _chunk_res = if skip_compiled_for_thunk {{
            None
        }} else {{
            match resolved.0 >> 6 {{"
        );
        for chunk_id in chunks {
            let bucket = Self::cgu_bucket(chunk_id);
            let _ = writeln!(
                self.out,
                "                {chunk_id} => cgu_{bucket}::dispatch_op_chunk_{chunk_id}(self, ctx, bump, cache.as_deref_mut(), resolved, sv, in_prime, args, span, depth),"
            );
        }
        let _ = writeln!(
            self.out,
            r#"                _ => None,
            }}
        }};
        if let Some(_r) = _chunk_res {{
            return _r;
        }}
        let r_idx = usize::from(resolved.0);
        if r_idx < self.spec.ops.len() {{
            let def = self.spec.op(resolved);
            if args.len() != def.params.len() {{
                return Err(fast_type_err(span, "Operator arity mismatch").with_frame(def.name.clone(), span));
            }}
            match &def.body {{
                OpBody::Expr(expr) => {{
                    let mut locals = Vec::with_capacity(def.params.len());
                    for (p, &a) in def.params.iter().zip(args.iter()) {{
                        let dl = match a {{
                            FastVal::Val(v) => FastDynLocal::Val(v),
                            FastVal::Thunk {{ id, captured, memo, in_prime }} => FastDynLocal::FastThunk {{
                                id,
                                captured,
                                memo,
                                in_prime,
                            }},
                            FastVal::Callable(FastCallable::Op(op2)) => FastDynLocal::Call(FastDynCall::Op(op2)),
                            FastVal::Callable(FastCallable::Closure {{ id, captured }}) => {{
                                FastDynLocal::Call(FastDynCall::FastClosure {{ id, captured }})
                            }}
                        }};
                        locals.push((p.local, dl));
                    }}
                    self.eval_hir_dyn(ctx, bump, cache, expr, sv, in_prime, &mut locals, depth + 1)
                        .map_err(|err| err.with_frame(def.name.clone(), span))
                }}
                OpBody::Constant(cid) => if !def.params.is_empty() {{
                    Err(EvalError::new(
                        EvalErrorKind::ConfigError {{
                            message: format!("Higher-order constant `{{}}` must be overridden with `<-`", def.name),
                        }},
                        span,
                    ))
                }} else {{
                    ctx.const_aval(*cid).ok_or_else(|| EvalError::new(
                        EvalErrorKind::ConfigError {{
                            message: format!("Constant `{{}}` is not assigned a value", def.name),
                        }},
                        span,
                    ))
                }},
                OpBody::Extern(eid) => ctx.extern_aval(*eid).ok_or_else(|| EvalError::new(
                    EvalErrorKind::EvalFailure {{
                        message: format!("Extern symbol `{{}}` is not bound", def.name),
                    }},
                    span,
                )),
            }}
        }} else {{
            Err(EvalError::new(
                EvalErrorKind::ConfigError {{
                    message: format!("Unknown operator id {{}}", resolved.0),
                }},
                span,
            ))
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn dispatch_act_fast<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        op: OpId,
        args: &[FastVal<'a>],
        span: Span,
        cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        if solver.depth > MAX_RECURSION_DEPTH {{
            return Err(fast_depth_err(span));
        }}
        let resolved = solver.ctx.resolve_op(op);
        let skip_compiled_for_thunk = args.iter().any(|a| matches!(a, FastVal::Thunk {{ .. }}))
            && solver
                .eval
                .spec
                .ops
                .get(usize::from(resolved.0))
                .is_some_and(|d| d.params.iter().all(|p| p.arity == 0));
        if solver.is_init || skip_compiled_for_thunk {{
            return self.eval_act_op_dyn(solver, resolved, args, span, cont);
        }}
        match resolved.0 {{"#
        );
        for op in &self.spec.ops {
            if !self.analysis.can_bind_fast_act[usize::from(op.id.0)] {
                continue;
            }
            let fname = Self::fn_path_act(op);
            let n = op.params.len();
            let first_order = op.params.iter().all(|p| p.arity == 0);
            let op_name = escape_rust_str(&op.name);
            let _ = writeln!(self.out, "            {} => {{", op.id.0);
            let _ = writeln!(
                self.out,
                "                if args.len() != {n} {{ return Err(fast_type_err(span, \"Operator `{op_name}` arity mismatch\")); }}"
            );
            if first_order && n > 0 {
                for i in 0..n {
                    let _ = writeln!(
                        self.out,
                        "                let _fa_{i} = match args[{i}] {{ FastVal::Val(v) => v, _ => {{ let (_ctx, _bump, _d) = (solver.ctx, solver.bump, solver.depth); let (_sv, _ca) = solver.split_sv_cache(); self.resolve_fast_val(_ctx, _bump, _ca, args[{i}], &_sv, false, span, _d)? }} }};"
                    );
                }
                let _ = write!(self.out, "                {fname}(solver, ");
                for i in 0..n {
                    let _ = write!(self.out, "_fa_{i}, ");
                }
            } else {
                let _ = write!(self.out, "                {fname}(solver, ");
                for i in 0..n {
                    let _ = write!(self.out, "args[{i}], ");
                }
            }
            let _ = writeln!(self.out, "span, cont)");
            let _ = writeln!(self.out, "            }}");
        }
        let _ = writeln!(
            self.out,
            r#"            _ => {{
                if solver.ctx.op_is_state_or_const(resolved)
                    && !args.iter().any(|a| matches!(a, FastVal::Callable(_)))
                {{
                    let (_ctx, _bump, _d) = (solver.ctx, solver.bump, solver.depth);
                    let _ok = {{
                        let (_sv, _ca) = solver.split_sv_cache();
                        self.dispatch_op_fast(_ctx, _bump, _ca, resolved, &_sv, false, args, span, _d)?.as_bool(span)?
                    }};
                    if _ok {{ cont(solver) }} else {{ Ok(true) }}
                }} else {{
                    self.eval_act_op_dyn(solver, resolved, args, span, cont)
                }}
            }}
        }}
    }}

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_act_op_dyn<'r, 'c, 's, 'a>(
        &self,
        solver: &mut FastActSolver<'r, 'c, 's, 'a>,
        op: OpId,
        args: &[FastVal<'a>],
        span: Span,
        cont: &mut (dyn FnMut(&mut FastActSolver<'r, 'c, 's, 'a>) -> EvalResult<bool> + '_),
    ) -> EvalResult<bool> {{
        let idx = usize::from(op.0);
        if idx >= solver.eval.spec.ops.len() {{
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {{
                    message: format!("Unknown operator id {{}}", op.0),
                }},
                span,
            ));
        }}
        let def = solver.eval.spec.op(op);
        if args.len() != def.params.len() {{
            return Err(fast_type_err(span, "Operator arity mismatch").with_frame(def.name.clone(), span));
        }}
        match &def.body {{
            OpBody::Expr(expr) => {{
                let mut locals = Vec::with_capacity(def.params.len());
                for (p, &a) in def.params.iter().zip(args.iter()) {{
                    let dl = match a {{
                        FastVal::Val(v) => FastDynLocal::Val(v),
                        FastVal::Thunk {{ id, captured, memo, in_prime }} => FastDynLocal::FastThunk {{
                            id,
                            captured,
                            memo,
                            in_prime,
                        }},
                        FastVal::Callable(FastCallable::Op(op2)) => FastDynLocal::Call(FastDynCall::Op(op2)),
                        FastVal::Callable(FastCallable::Closure {{ id, captured }}) => {{
                            FastDynLocal::Call(FastDynCall::FastClosure {{ id, captured }})
                        }}
                    }};
                    locals.push((p.local, dl));
                }}
                let eval_ref = solver.eval;
                let _saved_action = solver.cur_action;
                if !solver.is_init
                    && solver.cur_action.is_none()
                    && def.level == OpLevel::Action
                    && !matches!(
                        expr,
                        HirExpr::Or(_, _) | HirExpr::And(_, _) | HirExpr::Exists {{ .. }}
                    )
                {{
                    solver.cur_action = fast_op_name_span(op);
                }}
                let saved_depth = solver.depth;
                solver.depth += 1;
                let mut st = FastDynActState {{
                    solver,
                    locals,
                }};
                let res = eval_ref.solve_hir_dyn(&mut st, expr, &mut |st2| cont(st2.solver));
                st.solver.depth = saved_depth;
                st.solver.cur_action = _saved_action;
                res.map_err(|err| err.with_frame(def.name.clone(), span))
            }}
            _ => {{
                let (_ctx, _bump, _d) = (solver.ctx, solver.bump, solver.depth);
                let _ok = {{
                    let (_sv, _ca) = solver.split_sv_cache();
                    self.dispatch_op_fast(_ctx, _bump, _ca, op, &_sv, false, args, span, _d)?
                        .as_bool(span)?
                }};
                if _ok {{ cont(solver) }} else {{ Ok(true) }}
            }}
        }}
    }}
}}

impl eistla_runtime::FastSpecEvaluator for {sname} {{
    fn static_shapes(&self) -> &'static [&'static [StrId]] {{
        FAST_STATIC_SHAPES
    }}

    fn memo_counts(&self) -> (usize, usize, usize) {{
        ({c0}, {c1}, {c2})
    }}

    fn memo0_slot_deps(&self) -> &'static [eistla_runtime::Memo0Dep] {{
        FAST_MEMO0_SLOT_DEPS
    }}

    #[cold]
    #[inline(never)]
    fn generate_init_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        init_op: OpId,
        emit: &mut (dyn FnMut(&[eistla_ir::AVal<'a>]) -> EvalResult<bool> + '_),
    ) -> EvalResult<()> {{
        let resolved = ctx.resolve_op(init_op);
        let span = self.spec.op(resolved).span;
        let mut solver = FastActSolver::new(self, ctx, bump, None, true, &[]);
        let _ = self.dispatch_act_fast(&mut solver, resolved, &[], span, &mut |s| {{
            if !s.all_bound() {{
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {{
                        message: format!(
                            "Variable `{{}}` is not constrained by Init",
                            s.first_unbound_name()
                        ),
                    }},
                    span,
                ));
            }}
            emit_solver_init_slice(s, span, emit)
        }})?;
        Ok(())
    }}

    fn generate_next_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: &mut eistla_runtime::StateCache<'_, 'a>,
        next_op: OpId,
        cur: &[eistla_ir::AVal<'a>],
        emit: &mut eistla_runtime::FastTransitionSink<'a, '_>,
    ) -> EvalResult<()> {{
        let resolved = ctx.resolve_op(next_op);
        let span = self.spec.op(resolved).span;
        let mut solver = FastActSolver::new(self, ctx, bump, Some(cache), false, cur);
        let _ = self.dispatch_act_fast(&mut solver, resolved, &[], span, &mut |s| {{
            if !s.all_bound() {{
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {{
                        message: format!(
                            "Variable `{{}}` is not completely specified by Next",
                            s.first_unbound_name()
                        ),
                    }},
                    span,
                ));
            }}
            let changed = s.compute_changed_vars();
            let (name, sp) = match s.cur_action {{
                Some((n, sp)) => (Some(n), Some(sp)),
                None => (None, None),
            }};
            emit_solver_next_slice(s, changed, name, sp, span, emit)
        }})?;
        Ok(())
    }}

    fn eval_op_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        cur: &[eistla_ir::AVal<'a>],
        next: Option<&[eistla_ir::AVal<'a>]>,
        in_prime: bool,
        args: &[eistla_ir::AVal<'a>],
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        let resolved = ctx.resolve_op(op);
        let span = self.spec.op(resolved).span;
        let sv = FastStateView::complete(cur, next);
        let fargs: Vec<FastVal<'a>> = args.iter().copied().map(FastVal::Val).collect();
        self.dispatch_op_fast(ctx, bump, cache, resolved, &sv, in_prime, &fargs, span, 0)
    }}

    fn eval_expr_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        expr: &HirExpr,
        cur: &[eistla_ir::AVal<'a>],
        next: Option<&[eistla_ir::AVal<'a>]>,
        in_prime: bool,
    ) -> EvalResult<eistla_ir::AVal<'a>> {{
        let sv = FastStateView::complete(cur, next);
        let mut locals = Vec::new();
        self.eval_hir_dyn(ctx, bump, cache, expr, &sv, in_prime, &mut locals, 0)
    }}"#
        );

        let _ = writeln!(
            self.out,
            r"
    #[allow(unused_variables, unused_mut)]
    fn eval_box_action_compiled<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sub_idx: u16,
        cur: &[eistla_ir::AVal<'a>],
        next: &[eistla_ir::AVal<'a>],
    ) -> Option<EvalResult<eistla_ir::AVal<'a>>> {{"
        );
        if self.box_action_targets.is_empty() {
            let _ = writeln!(self.out, "        None");
        } else {
            let _ = writeln!(
                self.out,
                "        let sv = FastStateView::complete(cur, Some(next));"
            );
            let _ = writeln!(self.out, "        match (op.0, sub_idx) {{");
            for (op_id, sub_idx, fname) in &self.box_action_targets {
                let _ = writeln!(
                    self.out,
                    "            ({op_id}, {sub_idx}) => Some({fname}(self, ctx, bump, cache, &sv)),"
                );
            }
            let _ = writeln!(self.out, "            _ => None,");
            let _ = writeln!(self.out, "        }}");
        }
        let _ = writeln!(self.out, "    }}");

        let _ = writeln!(
            self.out,
            r"
    #[allow(unused_variables, unused_mut)]
    fn eval_box_inv_compiled<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        sub_idx: u16,
        cur: &[eistla_ir::AVal<'a>],
    ) -> Option<EvalResult<eistla_ir::AVal<'a>>> {{"
        );
        if self.box_inv_targets.is_empty() {
            let _ = writeln!(self.out, "        None");
        } else {
            let _ = writeln!(
                self.out,
                "        let sv = FastStateView::complete(cur, None);"
            );
            let _ = writeln!(self.out, "        match (op.0, sub_idx) {{");
            for (op_id, sub_idx, fname) in &self.box_inv_targets {
                let _ = writeln!(
                    self.out,
                    "            ({op_id}, {sub_idx}) => Some({fname}(self, ctx, bump, cache, &sv)),"
                );
            }
            let _ = writeln!(self.out, "            _ => None,");
            let _ = writeln!(self.out, "        }}");
        }
        let _ = writeln!(self.out, "    }}");
        if !self.masked_inv_targets.is_empty() {
            let _ = writeln!(
                self.out,
                r"
    #[allow(unused_variables, unused_mut)]
    fn eval_inv_masked_fast<'a>(
        &self,
        ctx: &'a eistla_runtime::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        cache: Option<&mut eistla_runtime::StateCache<'_, 'a>>,
        op: OpId,
        cur: &[eistla_ir::AVal<'a>],
        conjunct_mask: u64,
    ) -> Option<EvalResult<eistla_ir::AVal<'a>>> {{
        let resolved = ctx.resolve_op(op);
        let sv = FastStateView::complete(cur, None);
        let span = self.spec.op(resolved).span;
        match resolved.0 {{"
            );
            for (op_id, fpath, op_name) in &self.masked_inv_targets {
                let _ = writeln!(
                    self.out,
                    "            {op_id} => Some(fast_frame({fpath}(self, ctx, bump, cache, &sv, false, conjunct_mask, span, 0), \"{op_name}\", span)),"
                );
            }
            let _ = writeln!(self.out, "            _ => None,");
            let _ = writeln!(self.out, "        }}");
            let _ = writeln!(self.out, "    }}");
        }
        let _ = writeln!(self.out, "}}");

        if self.spec.vars.len() <= 128 {
            let _ = writeln!(
                self.out,
                r"#[inline]
fn emit_solver_init_slice<'r, 'c, 's, 'a>(
    solver: &FastActSolver<'r, 'c, 's, 'a>,
    _span: Span,
    emit: &mut (dyn FnMut(&[eistla_ir::AVal<'a>]) -> EvalResult<bool> + '_),
) -> EvalResult<bool> {{
    emit(&solver.partial)
}}

#[inline]
fn emit_solver_next_slice<'r, 'c, 's, 'a>(
    solver: &FastActSolver<'r, 'c, 's, 'a>,
    changed: u128,
    name: Option<&'static str>,
    sp: Option<Span>,
    _span: Span,
    emit: &mut eistla_runtime::FastTransitionSink<'a, '_>,
) -> EvalResult<bool> {{
    emit(&solver.partial, changed, name, sp)
}}"
            );
        } else {
            let _ = writeln!(
                self.out,
                r"#[inline]
fn emit_solver_init_slice<'r, 'c, 's, 'a>(
    solver: &FastActSolver<'r, 'c, 's, 'a>,
    span: Span,
    emit: &mut (dyn FnMut(&[eistla_ir::AVal<'a>]) -> EvalResult<bool> + '_),
) -> EvalResult<bool> {{
    let mut buf = Vec::with_capacity(solver.partial.len());
    for (idx, opt) in solver.partial.iter().enumerate() {{
        buf.push((*opt).ok_or_else(|| EvalError::new(
            EvalErrorKind::UnboundVar {{ var: solver.eval.spec.vars[idx].name.clone() }},
            span,
        ))?);
    }}
    emit(&buf)
}}

#[inline]
fn emit_solver_next_slice<'r, 'c, 's, 'a>(
    solver: &FastActSolver<'r, 'c, 's, 'a>,
    changed: u128,
    name: Option<&'static str>,
    sp: Option<Span>,
    span: Span,
    emit: &mut eistla_runtime::FastTransitionSink<'a, '_>,
) -> EvalResult<bool> {{
    let mut buf = Vec::with_capacity(solver.partial.len());
    for (idx, opt) in solver.partial.iter().enumerate() {{
        buf.push((*opt).ok_or_else(|| EvalError::new(
            EvalErrorKind::UnboundVar {{ var: solver.eval.spec.vars[idx].name.clone() }},
            span,
        ))?);
    }}
    emit(&buf, changed, name, sp)
}}"
            );
        }
    }
}

fn collect_free_locals_in_env(expr: &HirExpr, env: &LocalEnv) -> Vec<LocalId> {
    let mut seen = HashSet::new();
    let mut visited_bodies: HashSet<*const HirExpr> = HashSet::new();
    let mut work: VecDeque<*const HirExpr> = VecDeque::new();
    work.push_back(std::ptr::from_ref::<HirExpr>(expr));
    while let Some(ptr) = work.pop_front() {
        if !visited_bodies.insert(ptr) {
            continue;
        }
        // SAFETY: `expr` and every `LocalVarRepr::LazyHelper::body_ptr` point into `&'a CompiledSpec`.
        let cur = unsafe { &*ptr };
        collect_free_rec(cur, env, &mut seen, &mut work);
    }
    env.order
        .iter()
        .copied()
        .filter(|lid| seen.contains(lid))
        .collect()
}

fn collect_free_rec(
    expr: &HirExpr,
    env: &LocalEnv,
    seen: &mut HashSet<LocalId>,
    work: &mut VecDeque<*const HirExpr>,
) {
    match expr {
        HirExpr::LocalVar { local, .. } | HirExpr::LocalCall { local, .. }
            if env.bindings.contains_key(local) && seen.insert(*local) =>
        {
            if let Some(LocalVarRepr::LazyHelper { body_ptr, .. }) = env.bindings.get(local) {
                work.push_back(*body_ptr);
            }
        }
        _ => {}
    }
    visit_expr_children(expr, &mut |c| collect_free_rec(c, env, seen, work));
}

fn static_action_op_id(expr: &HirExpr) -> Option<OpId> {
    match expr {
        HirExpr::OpCall { op, .. } => Some(*op),
        HirExpr::Exists { body, .. } | HirExpr::Let { body, .. } => static_action_op_id(body),
        HirExpr::And(items, _) => items.iter().find_map(static_action_op_id),
        _ => None,
    }
}

#[derive(Clone)]
enum FastSetLeaf {
    Small(SmallSetConst),
    Builtin(BuiltinSet),
    Domain(String, Span),
    Plain(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArgEval {
    Eval,
    EvalIfMemoized,
    SkipUnused,
}

enum EqBindSide<'a> {
    Static {
        var: VarId,
        is_prime: bool,
        val_expr: &'a HirExpr,
    },
    Dyn {
        var_opt_expr: String,
        val_expr: &'a HirExpr,
    },
}

enum LazyCallPlan {
    EagerCompiled {
        arg_eval: Vec<ArgEval>,
        eval_order: Vec<usize>,
    },
    LazyDynamic,
    CompiledUnlessOverridden {
        guard_ops: Vec<OpId>,
        require_complete_cur: bool,
        arg_eval: Vec<ArgEval>,
        eval_order: Vec<usize>,
    },
    FuncWith {
        pf: usize,
        pk: usize,
        pv: usize,
        func_first: bool,
        guard_op: Option<OpId>,
    },
    SpeculativeCompiled {
        guard_ops: Vec<OpId>,
        require_complete_cur: bool,
        fastval_guards: Vec<String>,
        arg_eval: Vec<ArgEval>,
        eval_order: Vec<usize>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UncondLocalEval {
    EvaluatedTargetFirst,
    SafeTotalNoTarget,
    UnsafeOrNotFirst,
}

fn find_static_nested_prime_in_env(expr: &HirExpr, env: &LocalEnv) -> Option<Span> {
    fn rec(expr: &HirExpr, env: &LocalEnv, visiting: &mut HashSet<LocalId>) -> Option<Span> {
        match expr {
            HirExpr::Prime(_, sp) | HirExpr::Unchanged(_, sp) => Some(*sp),
            HirExpr::Enabled(_, _) => None,
            HirExpr::LocalVar { local, .. } => {
                if let Some(LocalVarRepr::LazyHelper { body_ptr, .. }) = env.bindings.get(local)
                    && visiting.insert(*local)
                {
                    // SAFETY: every `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let body = unsafe { &**body_ptr };
                    let found = rec(body, env, visiting);
                    visiting.remove(local);
                    found
                } else {
                    None
                }
            }
            _ => {
                let mut found = None;
                visit_expr_children(expr, &mut |c| {
                    if found.is_none() {
                        found = rec(c, env, visiting);
                    }
                });
                found
            }
        }
    }
    rec(expr, env, &mut HashSet::new())
}

fn collect_unchanged_0ary_ops_in_env(expr: &HirExpr, env: &LocalEnv, out: &mut Vec<(OpId, Span)>) {
    fn rec(
        expr: &HirExpr,
        env: &LocalEnv,
        out: &mut Vec<(OpId, Span)>,
        visiting: &mut HashSet<LocalId>,
    ) {
        match expr {
            HirExpr::Enabled(_, _) => {}
            HirExpr::LocalVar { local, .. } => {
                if let Some(LocalVarRepr::LazyHelper { body_ptr, .. }) = env.bindings.get(local)
                    && visiting.insert(*local)
                {
                    // SAFETY: every `LocalVarRepr::LazyHelper::body_ptr` points into `&'a CompiledSpec`.
                    let body = unsafe { &**body_ptr };
                    rec(body, env, out, visiting);
                    visiting.remove(local);
                }
            }
            HirExpr::OpCall { op, args, span } => {
                if args.is_empty() && !out.iter().any(|(existing, _)| existing == op) {
                    out.push((*op, *span));
                }
                for a in args {
                    rec(a, env, out, visiting);
                }
            }
            _ => visit_expr_children(expr, &mut |c| rec(c, env, out, visiting)),
        }
    }
    rec(expr, env, out, &mut HashSet::new());
}

enum PreparedSetTree<'a> {
    Leaf {
        expr: &'a HirExpr,
        leaf: FastSetLeaf,
    },
    Bin {
        op: BinOp,
        lhs: Box<PreparedSetTree<'a>>,
        rhs: Box<PreparedSetTree<'a>>,
    },
}

fn match_in_domain_local_cond(expr: &HirExpr) -> Option<(bool, LocalId, &HirExpr, &HirExpr, Span)> {
    match expr {
        HirExpr::BinOp {
            op: op @ (BinOp::In | BinOp::NotIn),
            lhs,
            rhs,
            ..
        } => {
            if let HirExpr::LocalVar { local, .. } = lhs.as_ref()
                && let HirExpr::Domain(f_expr, f_span) = rhs.as_ref()
            {
                Some((*op == BinOp::In, *local, lhs, f_expr, *f_span))
            } else {
                None
            }
        }
        HirExpr::Not(inner, _) => {
            if let HirExpr::BinOp {
                op: BinOp::In,
                lhs,
                rhs,
                ..
            } = inner.as_ref()
                && let HirExpr::LocalVar { local, .. } = lhs.as_ref()
                && let HirExpr::Domain(f_expr, f_span) = rhs.as_ref()
            {
                Some((false, *local, lhs, f_expr, *f_span))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn compute_side_effect_flags(spec: &CompiledSpec, treat_overridable_as_effect: bool) -> Vec<bool> {
    let n = spec.ops.len();
    let mut flags: Vec<bool> = spec
        .ops
        .iter()
        .map(|d| {
            (treat_overridable_as_effect && d.overridable)
                || match &d.body {
                    OpBody::Expr(e) => expr_has_direct_side_effect(e),
                    _ => false,
                }
        })
        .collect();
    for _ in 0..=n {
        let mut changed = false;
        for (i, d) in spec.ops.iter().enumerate() {
            if !flags[i]
                && let OpBody::Expr(e) = &d.body
                && expr_calls_flagged_op(e, &flags)
            {
                flags[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    flags
}

fn compute_observable_fx_flags(spec: &CompiledSpec) -> (bool, Vec<bool>) {
    let flags = compute_side_effect_flags(spec, true);
    let any_fx = spec
        .ops
        .iter()
        .any(|d| matches!(&d.body, OpBody::Expr(e) if expr_has_direct_side_effect(e)));
    (any_fx, flags)
}

fn expr_contains_local_or_local_call(expr: &HirExpr) -> bool {
    let mut hit = matches!(expr, HirExpr::LocalVar { .. } | HirExpr::LocalCall { .. });
    if !hit {
        visit_expr_children(expr, &mut |c| {
            if !hit && expr_contains_local_or_local_call(c) {
                hit = true;
            }
        });
    }
    hit
}

fn expr_primes_or_enables_any_local(expr: &HirExpr) -> bool {
    let mut hit = match expr {
        HirExpr::Prime(inner, _) | HirExpr::Unchanged(inner, _) | HirExpr::Enabled(inner, _) => {
            expr_contains_local_or_local_call(inner)
        }
        HirExpr::Always(..)
        | HirExpr::Eventually(..)
        | HirExpr::LeadsTo(..)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => expr_contains_local_or_local_call(expr),
        _ => false,
    };
    if !hit {
        visit_expr_children(expr, &mut |c| {
            if !hit && expr_primes_or_enables_any_local(c) {
                hit = true;
            }
        });
    }
    hit
}

fn compute_may_prime_param_flags(spec: &CompiledSpec) -> Vec<bool> {
    let mut non_temporal_arities = HashSet::new();
    let mut base: Vec<bool> = spec
        .ops
        .iter()
        .map(|d| {
            let primes_local = !d.params.is_empty()
                && matches!(&d.body, OpBody::Expr(e) if expr_primes_or_enables_any_local(e));
            if d.level != OpLevel::Temporal && primes_local {
                non_temporal_arities.insert(d.params.len());
            }
            !d.params.is_empty() && (d.level == OpLevel::Temporal || primes_local)
        })
        .collect();
    if non_temporal_arities.is_empty() {
        return base;
    }
    let mut overridable_flags: Vec<bool> = spec
        .ops
        .iter()
        .map(|d| {
            d.overridable
                && d.level != OpLevel::Temporal
                && non_temporal_arities.contains(&d.params.len())
        })
        .collect();
    let n = spec.ops.len();
    for _ in 0..=n {
        let mut changed = false;
        let mut arity_added = false;
        for (i, d) in spec.ops.iter().enumerate() {
            if !base[i]
                && !d.params.is_empty()
                && d.level != OpLevel::Temporal
                && let OpBody::Expr(e) = &d.body
                && (expr_calls_flagged_op(e, &base) || expr_calls_flagged_op(e, &overridable_flags))
            {
                base[i] = true;
                changed = true;
                if non_temporal_arities.insert(d.params.len()) {
                    arity_added = true;
                }
            }
        }
        if arity_added {
            for (j, d) in spec.ops.iter().enumerate() {
                if d.overridable
                    && d.level != OpLevel::Temporal
                    && non_temporal_arities.contains(&d.params.len())
                {
                    overridable_flags[j] = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    base
}

fn compute_huge_set_ctor_flags(spec: &CompiledSpec) -> Vec<bool> {
    let mut flags: Vec<bool> = spec
        .ops
        .iter()
        .map(|d| {
            d.is_recursive || matches!(&d.body, OpBody::Expr(e) if expr_has_huge_set_ctor(e, spec))
        })
        .collect();
    loop {
        let mut changed = false;
        for (i, d) in spec.ops.iter().enumerate() {
            if !flags[i]
                && let OpBody::Expr(e) = &d.body
                && expr_calls_flagged_op(e, &flags)
            {
                flags[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    flags
}

fn eval_const_int_hint(expr: &HirExpr, spec: &CompiledSpec, depth: u8) -> Option<i64> {
    if depth >= 4 {
        return None;
    }
    match expr {
        HirExpr::Int(v) => Some(*v),
        HirExpr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => eval_const_int_hint(expr, spec, depth + 1)?.checked_neg(),
        HirExpr::BinOp { op, lhs, rhs, .. } => {
            let l = eval_const_int_hint(lhs, spec, depth + 1)?;
            let r = eval_const_int_hint(rhs, spec, depth + 1)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                _ => None,
            }
        }
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let def = spec.op(*op);
            if def.overridable {
                return None;
            }
            let OpBody::Expr(body) = &def.body else {
                return None;
            };
            eval_const_int_hint(body, spec, depth + 1)
        }
        _ => None,
    }
}

fn expr_has_huge_set_ctor(expr: &HirExpr, spec: &CompiledSpec) -> bool {
    let mut hit = match expr {
        HirExpr::Subset(..)
        | HirExpr::FuncSet { .. }
        | HirExpr::RecordSet(..)
        | HirExpr::Cross(..)
        | HirExpr::Builtin {
            op: BuiltinOp::Permutations | BuiltinOp::Seq,
            ..
        } => true,
        HirExpr::BinOp {
            op: BinOp::Range,
            lhs,
            rhs,
            ..
        } => !matches!(
            (
                eval_const_int_hint(lhs, spec, 0),
                eval_const_int_hint(rhs, spec, 0),
            ),
            (Some(lo), Some(hi)) if hi.saturating_sub(lo) <= 64
        ),
        HirExpr::Let { defs, .. } => defs
            .iter()
            .enumerate()
            .any(|(i, d)| defs[i..].iter().any(|other| d.body.uses_local(other.local))),
        _ => false,
    };
    if !hit {
        visit_expr_children(expr, &mut |c| {
            if !hit && expr_has_huge_set_ctor(c, spec) {
                hit = true;
            }
        });
    }
    hit
}

fn expr_contains_temporal(expr: &HirExpr) -> bool {
    let mut bad = matches!(
        expr,
        HirExpr::Always(..)
            | HirExpr::Eventually(..)
            | HirExpr::LeadsTo(..)
            | HirExpr::BoxAction { .. }
            | HirExpr::WeakFairness { .. }
            | HirExpr::StrongFairness { .. }
    );
    if !bad {
        visit_expr_children(expr, &mut |c| {
            if !bad && expr_contains_temporal(c) {
                bad = true;
            }
        });
    }
    bad
}

fn expr_has_direct_side_effect(expr: &HirExpr) -> bool {
    let mut bad = matches!(
        expr,
        HirExpr::Builtin {
            op: BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert | BuiltinOp::RandomElement,
            ..
        }
    );
    if !bad {
        visit_expr_children(expr, &mut |c| {
            if !bad && expr_has_direct_side_effect(c) {
                bad = true;
            }
        });
    }
    bad
}

fn expr_calls_flagged_op(expr: &HirExpr, flags: &[bool]) -> bool {
    let mut hit = match expr {
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            flags.get(usize::from(op.0)).copied().unwrap_or(false)
        }
        HirExpr::LocalCall { .. } => true,
        _ => false,
    };
    if !hit {
        visit_expr_children(expr, &mut |c| {
            if !hit && expr_calls_flagged_op(c, flags) {
                hit = true;
            }
        });
    }
    hit
}

fn extract_compile_var(expr: &HirExpr) -> Option<(eistla_ir::VarId, bool)> {
    match expr {
        HirExpr::StateVar { var, .. } => Some((*var, false)),
        HirExpr::Prime(inner, _) => {
            if let HirExpr::StateVar { var, .. } = inner.as_ref() {
                Some((*var, true))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn push_pattern_locals(pat: &BinderPattern, out: &mut Vec<LocalId>) {
    match pat {
        BinderPattern::Single(id) => out.push(*id),
        BinderPattern::Tuple(ids) => out.extend(ids.iter().copied()),
    }
}

fn push_pattern_local_set(pat: &BinderPattern, out: &mut HashSet<LocalId>) {
    match pat {
        BinderPattern::Single(id) => {
            out.insert(*id);
        }
        BinderPattern::Tuple(ids) => {
            for &id in ids {
                out.insert(id);
            }
        }
    }
}

fn unique_used_locals(
    scope: &[LocalId],
    body: &HirExpr,
    params: &[LocalId],
    self_local: Option<LocalId>,
) -> Vec<LocalId> {
    let mut out = Vec::new();
    for &lid in scope {
        if params.contains(&lid) || self_local == Some(lid) || out.contains(&lid) {
            continue;
        }
        if crate::opt::expr_uses_local(body, lid) {
            out.push(lid);
        }
    }
    out
}

fn span_expr(sp: Span) -> String {
    let mut out = String::with_capacity(48);
    crate::hir_serialize::write_span(&mut out, sp);
    out
}

fn i64_lit_expr(n: i64) -> String {
    let mut out = String::with_capacity(24);
    crate::hir_serialize::write_i64_lit(&mut out, n);
    out
}

fn sanitize_fast_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("op");
    }
    out
}

fn escape_rust_str(s: &str) -> String {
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

const fn pure_func_key_uses_local(fkey: PureFuncKey, target: LocalId) -> bool {
    match fkey {
        PureFuncKey::LocalVar(lid)
        | PureFuncKey::LocalVarField(lid, _)
        | PureFuncKey::StateVarAppLocal(_, lid)
        | PureFuncKey::PureOp1Local(_, lid) => lid.0 == target.0,
        PureFuncKey::StateVar(_)
        | PureFuncKey::PrimeStateVar(_)
        | PureFuncKey::StateVarField(_, _) => false,
    }
}

fn expr_is_tiny_inline_leaf(expr: &HirExpr) -> bool {
    match expr {
        HirExpr::Bool(_)
        | HirExpr::Int(_)
        | HirExpr::Str(_)
        | HirExpr::BuiltinSet(_)
        | HirExpr::StateVar { .. }
        | HirExpr::LocalVar { .. }
        | HirExpr::Const { .. } => true,
        HirExpr::Builtin { op, args, .. } => {
            matches!(
                op,
                BuiltinOp::Len
                    | BuiltinOp::Head
                    | BuiltinOp::Tail
                    | BuiltinOp::Append
                    | BuiltinOp::Cardinality
                    | BuiltinOp::IsFiniteSet
            ) && args.iter().all(expr_is_tiny_inline_leaf)
        }
        HirExpr::Tuple(args, _) | HirExpr::SetEnum(args, _) => {
            args.iter().all(expr_is_tiny_inline_leaf)
        }
        HirExpr::RecordCtor(fields, _) => fields.iter().all(|(_, e)| expr_is_tiny_inline_leaf(e)),
        HirExpr::And(items, _) | HirExpr::Or(items, _) => {
            items.iter().all(expr_is_tiny_inline_leaf)
        }
        HirExpr::UnaryOp { expr: inner, .. }
        | HirExpr::Not(inner, _)
        | HirExpr::Domain(inner, _)
        | HirExpr::FieldAccess { record: inner, .. } => expr_is_tiny_inline_leaf(inner),
        HirExpr::Implies(lhs, rhs, _)
        | HirExpr::Iff(lhs, rhs, _)
        | HirExpr::BinOp { lhs, rhs, .. } => {
            expr_is_tiny_inline_leaf(lhs) && expr_is_tiny_inline_leaf(rhs)
        }
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            expr_is_tiny_inline_leaf(cond)
                && expr_is_tiny_inline_leaf(then_br)
                && expr_is_tiny_inline_leaf(else_br)
        }
        HirExpr::FuncApp { func, args, .. } => {
            expr_is_tiny_inline_leaf(func) && args.iter().all(expr_is_tiny_inline_leaf)
        }
        _ => false,
    }
}

#[derive(PartialEq, Eq)]
enum VarTreeShape {
    Var(VarId),
    Tuple(Vec<Self>),
}

fn extract_var_tuple_pair(
    spec: &CompiledSpec,
    side_fx: &[bool],
    lhs: &HirExpr,
    rhs: &HirExpr,
) -> Option<(Vec<VarId>, Vec<OpId>)> {
    for (prime_expr, base_expr) in [(lhs, rhs), (rhs, lhs)] {
        let mut guards = Vec::new();
        if let Some(primed_tree) = extract_var_tree(spec, side_fx, prime_expr, true, 0, &mut guards)
            && matches!(primed_tree, VarTreeShape::Tuple(_))
            && let Some(base_tree) =
                extract_var_tree(spec, side_fx, base_expr, false, 0, &mut guards)
            && primed_tree == base_tree
        {
            let mut vars_list = Vec::new();
            push_unique_vars(&primed_tree, &mut vars_list);
            if !vars_list.is_empty() {
                guards.sort_unstable_by_key(|id| id.0);
                guards.dedup();
                return Some((vars_list, guards));
            }
        }
    }
    None
}

fn extract_var_tree(
    spec: &CompiledSpec,
    side_fx: &[bool],
    expr: &HirExpr,
    want_prime: bool,
    depth: usize,
    guards: &mut Vec<OpId>,
) -> Option<VarTreeShape> {
    if depth > 8 {
        return None;
    }
    if want_prime {
        return match expr {
            HirExpr::Prime(inner, _) => {
                extract_var_tree(spec, side_fx, inner, false, depth + 1, guards)
            }
            HirExpr::Tuple(elems, _) if !elems.is_empty() => elems
                .iter()
                .map(|elem| extract_var_tree(spec, side_fx, elem, true, depth + 1, guards))
                .collect::<Option<Vec<_>>>()
                .map(VarTreeShape::Tuple),
            _ => None,
        };
    }
    match expr {
        HirExpr::StateVar { var, .. } => Some(VarTreeShape::Var(*var)),
        HirExpr::Tuple(elems, _) if !elems.is_empty() => elems
            .iter()
            .map(|elem| extract_var_tree(spec, side_fx, elem, false, depth + 1, guards))
            .collect::<Option<Vec<_>>>()
            .map(VarTreeShape::Tuple),
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let has_fx = side_fx.get(usize::from(op.0)).copied().unwrap_or(true);
            let def = spec.op(*op);
            if !has_fx
                && def.params.is_empty()
                && !def.is_recursive
                && def.level <= OpLevel::State
                && let OpBody::Expr(inner) = &def.body
            {
                guards.push(*op);
                extract_var_tree(spec, side_fx, inner, false, depth + 1, guards)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn push_unique_vars(tree: &VarTreeShape, out: &mut Vec<VarId>) {
    match tree {
        VarTreeShape::Var(v) => {
            if !out.contains(v) {
                out.push(*v);
            }
        }
        VarTreeShape::Tuple(items) => {
            for it in items {
                push_unique_vars(it, out);
            }
        }
    }
}
