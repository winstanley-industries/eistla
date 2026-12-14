//! Generic, spec-agnostic HIR analysis and optimization pattern matchers
//! consumed by both [`crate::emit`] and [`crate::fast_emit`].

use std::collections::{HashMap, HashSet};

use eistla_ir::{
    BinOp, Binder, BinderPattern, BuiltinOp, CompiledSpec, ExceptStep, HirExpr, LocalId, OpBody,
    OpId, OpLevel, StrId, UnaryOp, VarId,
};

/// Recursive self-call compilation strategy for first-order recursive operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecLoopKind<'a> {
    /// Strict tail recursion (`ApplyFrom`, `WriterFold`): every self-call is in tail position.
    Tail,
    /// Set-union tail accumulation (`ChainFrom`): `IF c THEN base ELSE step \cup Self(...)`.
    UnionAccum {
        cond: &'a HirExpr,
        base: &'a HirExpr,
        step: &'a HirExpr,
        call_args: &'a [HirExpr],
    },
    /// Sequence-concat tail accumulation (`LogFrom`):
    /// `lhs \o (IF c THEN base ELSE Self(...))` or `IF c THEN base ELSE lhs \o Self(...)`.
    SeqConcatAccum {
        prefix: &'a HirExpr,
        cond: &'a HirExpr,
        base: &'a HirExpr,
        call_args: &'a [HirExpr],
        always_eval_prefix: bool,
    },
}

/// Constant small set fold candidate (fits inline 64-bit mask without heap/arena allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmallSetConst {
    /// Set of integers all in `0..64`.
    IntMask(u64),
    /// Set of strings all with `StrId.0 < 64`.
    StrMask(u64),
}

/// Matched singleton `CHOOSE` idiom (`CHOOSE _ \in {e} : pred` or `CHOOSE _ \in {body : pat \in {init}} : pred`).
#[derive(Clone, Debug)]
pub enum SingletonChoose<'a> {
    /// `CHOOSE pat \in {elem} : pred`
    Direct {
        binder_pat: &'a BinderPattern,
        elem: &'a HirExpr,
        pred: &'a HirExpr,
    },
    /// `CHOOSE outer_pat \in {map_expr : inner_pat \in {init_expr}} : pred`
    Mapped {
        outer_pat: &'a BinderPattern,
        inner_pat: &'a BinderPattern,
        init_expr: &'a HirExpr,
        map_expr: &'a HirExpr,
        pred: &'a HirExpr,
    },
}

/// Matched O(|S|) `CHOOSE x \in S : [guard(x) /\] \A y \in S : [guard(y) =>] key(y) <= key(x)` (or `>=`).
#[derive(Clone, Debug)]
pub struct ArgExtremum<'a> {
    pub x_local: LocalId,
    pub set: &'a HirExpr,
    pub guard: Option<&'a HirExpr>,
    pub key: &'a HirExpr,
    pub find_max: bool,
}

/// Matched `[x \in DOMAIN f \cup {k} |-> IF x = k THEN v ELSE f[x]]` (`With(f, k, v)`) idiom.
#[derive(Clone, Debug)]
pub struct FuncWithMatch<'a> {
    pub func: &'a HirExpr,
    pub key: &'a HirExpr,
    pub val: &'a HirExpr,
    pub func_first: bool,
}

/// Matched `[x \in DOMAIN f \ ks |-> f[x]]` (`Without(f, ks)`) idiom.
#[derive(Clone, Debug)]
pub struct FuncWithoutMatch<'a> {
    pub func: &'a HirExpr,
    pub keys_set: &'a HirExpr,
}

/// Matched `[x \in {y \in DOMAIN f : pred(y)} |-> body(x)]` comprehension over filtered domain.
#[derive(Clone, Debug)]
pub struct FilteredDomainFuncCtor<'a> {
    pub x_local: LocalId,
    pub y_local: LocalId,
    pub func: &'a HirExpr,
    pub pred: &'a HirExpr,
    pub body: &'a HirExpr,
}

/// Matched `[x \in DOMAIN f |-> body(x)]` domain-mapped function constructor.
#[derive(Clone, Debug)]
pub struct DomainFuncCtor<'a> {
    pub x_local: LocalId,
    pub func: &'a HirExpr,
    pub body: &'a HirExpr,
}

/// Pure, side-effect-free function expression eligible for `(key, val)` register substitution
/// inside `DOMAIN f` iterations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PureFuncKey {
    StateVar(VarId),
    PrimeStateVar(VarId),
    LocalVar(LocalId),
    StateVarField(VarId, StrId),
    LocalVarField(LocalId, StrId),
    StateVarAppLocal(VarId, LocalId),
    PureOp1Local(OpId, LocalId),
}

/// Static dependency descriptor for a `memo0` slot (either a zero-ary `State` operator
/// or a parameter-independent pure subexpression hoisted out of a multi-arg operator).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Memo0SlotDep {
    None,
    Op(OpId),
    Expr {
        direct_vars: u128,
        called_ops: Vec<OpId>,
    },
}

/// Compile-time field projection for 1- or 2-parameter state operators whose first parameter is a
/// record from which only 1 or 2 named fields are ever read (e.g. `ImageHard(m)`, `Live(m)`, `RunEnd(m, id)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoProj {
    Param0OneField {
        field: StrId,
        guard_ops: Vec<OpId>,
    },
    Param0TwoFields {
        field0: StrId,
        field1: StrId,
        guard_ops: Vec<OpId>,
    },
    Param0OneFieldWithParam1 {
        field: StrId,
        guard_ops: Vec<OpId>,
    },
}

/// Whole-spec static analysis summary driving both legacy action slimming and fast AOT emission.
pub struct SpecAnalysis<'a> {
    pub static_shapes: Vec<Vec<StrId>>,
    pub shape_id_by_fields: HashMap<Vec<StrId>, u16>,
    #[allow(dead_code)]
    pub can_bind_in_next: Vec<bool>,
    #[allow(dead_code)]
    pub can_bind_in_init: Vec<bool>,
    #[allow(dead_code)]
    pub can_bind_action: Vec<bool>,
    pub can_bind_fast_act: Vec<bool>,
    pub op_has_cyclic_zero_ary_let: Vec<bool>,
    pub op_called_as_value: Vec<bool>,
    pub op_ast_size: Vec<usize>,
    pub memo0_slot: Vec<Option<usize>>,
    pub memo1_slot: Vec<Option<usize>>,
    pub memo2_slot: Vec<Option<usize>>,
    pub memo_counts: (usize, usize, usize),
    pub memo0_slot_deps: Vec<Memo0SlotDep>,
    #[allow(dead_code)]
    pub calls_self: Vec<bool>,
    pub op_can_recurse: Vec<bool>,
    pub memo_proj: Vec<Option<MemoProj>>,
    pub param_indep_hoists: Vec<Vec<(usize, usize)>>,
    pub rec_loop: Vec<Option<RecLoopKind<'a>>>,
}

/// Analyzes `spec` in a single fast pass without modifying any HIR nodes.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn analyze_spec(spec: &CompiledSpec) -> SpecAnalysis<'_> {
    let mut static_shapes = Vec::new();
    let mut shape_id_by_fields = HashMap::new();
    for op in &spec.ops {
        if let OpBody::Expr(expr) = &op.body {
            collect_shapes_rec(expr, &mut static_shapes, &mut shape_id_by_fields);
        }
    }
    for assume in &spec.assumes {
        collect_shapes_rec(&assume.expr, &mut static_shapes, &mut shape_id_by_fields);
    }

    let n_ops = spec.ops.len();
    let can_bind_in_next = compute_next_bind_flags(spec, true);
    let can_bind_in_init = compute_init_bind_flags(spec);
    let can_bind_action: Vec<bool> = (0..n_ops)
        .map(|i| can_bind_in_next[i] || can_bind_in_init[i])
        .collect();

    let op_has_cyclic_zero_ary_let: Vec<bool> = spec
        .ops
        .iter()
        .map(|op| matches!(&op.body, OpBody::Expr(expr) if expr_has_cyclic_zero_ary_let(expr)))
        .collect();
    let fast_can_bind_next = compute_next_bind_flags(spec, false);
    let can_bind_fast_act: Vec<bool> = (0..n_ops)
        .map(|i| {
            !op_has_cyclic_zero_ary_let[i]
                && !matches!(
                    &spec.ops[i].body,
                    OpBody::Expr(HirExpr::FuncCtor { .. } | HirExpr::RecFunc { .. })
                )
                && (spec.ops[i].params.iter().any(|p| p.arity > 0)
                    || spec.ops[i].level == OpLevel::Action)
                && fast_can_bind_next[i]
        })
        .collect();
    let op_called_as_value = compute_op_called_as_value(spec, &can_bind_fast_act);

    let op_ast_size: Vec<usize> = spec
        .ops
        .iter()
        .map(|op| match &op.body {
            OpBody::Expr(expr) => expr_ast_size(expr),
            OpBody::Constant(_) | OpBody::Extern(_) => 0,
        })
        .collect();

    let mut memo0_slot = vec![None; n_ops];
    let mut memo1_slot = vec![None; n_ops];
    let mut memo2_slot = vec![None; n_ops];
    let (mut c0, mut c1, mut c2) = (0usize, 0usize, 0usize);

    let calls_self: Vec<bool> = spec
        .ops
        .iter()
        .map(|op| {
            if let OpBody::Expr(expr) = &op.body {
                expr_calls_op(expr, op.id)
            } else {
                false
            }
        })
        .collect();
    let mut rec_loop = vec![None; n_ops];
    let op_can_recurse = compute_op_can_recurse(spec, &calls_self);
    let mut memo_proj = vec![None; n_ops];
    let mut memo0_slot_deps = Vec::new();
    assign_arg_memo_slots(
        spec,
        &calls_self,
        &mut memo0_slot,
        &mut memo0_slot_deps,
        &mut memo1_slot,
        &mut memo2_slot,
        &mut memo_proj,
        &mut rec_loop,
        &mut c0,
        &mut c1,
        &mut c2,
    );
    let param_indep_hoists = collect_param_indep_hoists(
        spec,
        &calls_self,
        &memo0_slot,
        &mut memo0_slot_deps,
        &mut c0,
    );
    debug_assert_eq!(memo0_slot_deps.len(), c0);

    SpecAnalysis {
        static_shapes,
        shape_id_by_fields,
        can_bind_in_next,
        can_bind_in_init,
        can_bind_action,
        can_bind_fast_act,
        op_has_cyclic_zero_ary_let,
        op_called_as_value,
        op_ast_size,
        memo0_slot,
        memo1_slot,
        memo2_slot,
        memo_counts: (c0, c1, c2),
        memo0_slot_deps,
        calls_self,
        op_can_recurse,
        memo_proj,
        param_indep_hoists,
        rec_loop,
    }
}

#[allow(clippy::too_many_arguments)]
fn assign_arg_memo_slots<'a>(
    spec: &'a CompiledSpec,
    calls_self: &[bool],
    memo0_slot: &mut [Option<usize>],
    memo0_slot_deps: &mut Vec<Memo0SlotDep>,
    memo1_slot: &mut [Option<usize>],
    memo2_slot: &mut [Option<usize>],
    memo_proj: &mut [Option<MemoProj>],
    rec_loop: &mut [Option<RecLoopKind<'a>>],
    c0: &mut usize,
    c1: &mut usize,
    c2: &mut usize,
) {
    for (idx, op) in spec.ops.iter().enumerate() {
        let first_order = op.params.iter().all(|p| p.arity == 0);
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        let self_calls = calls_self[idx];
        if first_order && op.level <= OpLevel::State {
            match op.params.len() {
                0 if op.level == OpLevel::State && expr_is_nontrivial(expr) => {
                    memo0_slot[idx] = Some(*c0);
                    memo0_slot_deps.push(Memo0SlotDep::Op(op.id));
                    *c0 += 1;
                }
                1 if self_calls || expr_is_expensive_for_arg_memo(spec, expr, calls_self) => {
                    if let Some((fields, guard_ops)) =
                        analyze_param0_field_projection(spec, op.params[0].local, expr)
                    {
                        match fields.as_slice() {
                            [f0] => {
                                memo1_slot[idx] = Some(*c1);
                                *c1 += 1;
                                memo_proj[idx] = Some(MemoProj::Param0OneField {
                                    field: *f0,
                                    guard_ops,
                                });
                            }
                            [f0, f1] => {
                                memo2_slot[idx] = Some(*c2);
                                *c2 += 1;
                                memo_proj[idx] = Some(MemoProj::Param0TwoFields {
                                    field0: *f0,
                                    field1: *f1,
                                    guard_ops,
                                });
                            }
                            _ => {
                                memo1_slot[idx] = Some(*c1);
                                *c1 += 1;
                            }
                        }
                    } else {
                        memo1_slot[idx] = Some(*c1);
                        *c1 += 1;
                    }
                }
                2 if self_calls || expr_is_expensive_for_arg_memo(spec, expr, calls_self) => {
                    if let Some((fields, guard_ops)) =
                        analyze_param0_field_projection(spec, op.params[0].local, expr)
                        && let [f0] = fields.as_slice()
                    {
                        memo_proj[idx] = Some(MemoProj::Param0OneFieldWithParam1 {
                            field: *f0,
                            guard_ops,
                        });
                    }
                    memo2_slot[idx] = Some(*c2);
                    *c2 += 1;
                }
                _ => {}
            }
        }
        if first_order && self_calls {
            rec_loop[idx] = classify_rec_loop(op.id, expr);
        }
    }
}

fn collect_param_indep_hoists(
    spec: &CompiledSpec,
    calls_self: &[bool],
    memo0_slot: &[Option<usize>],
    memo0_slot_deps: &mut Vec<Memo0SlotDep>,
    c0: &mut usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut param_indep_hoists = vec![Vec::new(); spec.ops.len()];
    for (idx, op) in spec.ops.iter().enumerate() {
        let first_order = op.params.iter().all(|p| p.arity == 0);
        if first_order
            && op.level == OpLevel::State
            && !op.params.is_empty()
            && !op.is_recursive
            && !calls_self[idx]
            && let OpBody::Expr(expr) = &op.body
        {
            let param_locals: HashSet<LocalId> = op.params.iter().map(|p| p.local).collect();
            let mut seen_ptrs = HashSet::new();
            for h in find_licm_hoists(expr, &param_locals) {
                if matches!(h, HirExpr::Forall { .. } | HirExpr::Exists { .. }) {
                    continue;
                }
                if let HirExpr::OpCall {
                    op: callee, args, ..
                } = h
                    && args.is_empty()
                {
                    let cdef = spec.op(*callee);
                    if (cdef.level == OpLevel::Constant && !cdef.is_recursive)
                        || memo0_slot
                            .get(usize::from(callee.0))
                            .is_some_and(Option::is_some)
                    {
                        continue;
                    }
                }
                if is_safe_param_indep_hoist(spec, h) {
                    let ptr = std::ptr::from_ref::<HirExpr>(h) as usize;
                    if seen_ptrs.insert(ptr) {
                        param_indep_hoists[idx].push((ptr, *c0));
                        memo0_slot_deps.push(collect_hoist_static_deps(spec, h));
                        *c0 += 1;
                    }
                }
            }
        }
    }
    param_indep_hoists
}

fn collect_hoist_static_deps(spec: &CompiledSpec, expr: &HirExpr) -> Memo0SlotDep {
    let mut direct_vars = 0u128;
    let mut called_ops = Vec::new();
    if !collect_hoist_deps_rec(spec, expr, &mut direct_vars, &mut called_ops) {
        return Memo0SlotDep::None;
    }
    called_ops.sort_unstable_by_key(|id| id.0);
    called_ops.dedup();
    Memo0SlotDep::Expr {
        direct_vars,
        called_ops,
    }
}

fn collect_hoist_deps_rec(
    spec: &CompiledSpec,
    expr: &HirExpr,
    direct_vars: &mut u128,
    called_ops: &mut Vec<OpId>,
) -> bool {
    // Caller `collect_hoist_static_deps` only runs on expressions accepted by `is_safe_param_indep_hoist`.
    match expr {
        HirExpr::StateVar { var, .. } => {
            if var.0 >= 128 {
                return false;
            }
            *direct_vars |= 1u128 << var.0;
        }
        HirExpr::OpCall { op, .. } | HirExpr::Const { op, .. } => {
            debug_assert!(spec.op(*op).level <= OpLevel::State);
            called_ops.push(*op);
        }
        _ => {}
    }
    let mut ok = true;
    visit_expr_children(expr, &mut |child| {
        if ok && !collect_hoist_deps_rec(spec, child, direct_vars, called_ops) {
            ok = false;
        }
    });
    ok
}

/// Visits every immediate sub-expression child of `expr`.
#[allow(clippy::too_many_lines)]
pub fn visit_expr_children<'a, F>(expr: &'a HirExpr, f: &mut F)
where
    F: FnMut(&'a HirExpr),
{
    expr.visit_children(f);
}

/// Returns `true` iff `expr` contains a mutual `LET` group where a parameterized local
/// references a 0-ary `LET` sibling (either forward or cyclically).
#[must_use]
pub fn expr_has_cyclic_zero_ary_let(expr: &HirExpr) -> bool {
    if let HirExpr::Let { defs, .. } = expr {
        let mut i = 0usize;
        while i < defs.len() {
            if defs[i].params.is_empty() {
                if defs[i..].iter().any(|d| defs[i].body.uses_local(d.local)) {
                    return true;
                }
                i += 1;
            } else {
                let end = eistla_ir::LocalOpDef::mutual_group_end(defs, i);
                if end - i >= 2 {
                    let slice = &defs[i..end];
                    let has_zero_dep = slice.iter().any(|pd| {
                        !pd.params.is_empty()
                            && slice.iter().any(|zd| {
                                zd.params.is_empty()
                                    && !pd.params.iter().any(|p| p.local == zd.local)
                                    && pd.body.uses_local(zd.local)
                            })
                    });
                    if has_zero_dep {
                        return true;
                    }
                }
                i = end;
            }
        }
    }
    let mut found = false;
    expr.visit_children(&mut |c| {
        if !found && expr_has_cyclic_zero_ary_let(c) {
            found = true;
        }
    });
    found
}

fn collect_shapes_rec(
    expr: &HirExpr,
    static_shapes: &mut Vec<Vec<StrId>>,
    by_fields: &mut HashMap<Vec<StrId>, u16>,
) {
    if let HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) = expr
        && !fields.is_empty()
    {
        let mut sorted: Vec<StrId> = fields.iter().map(|(s, _)| *s).collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() < 255
            && !by_fields.contains_key(&sorted)
            && let Ok(sid) = u16::try_from(static_shapes.len())
        {
            by_fields.insert(sorted.clone(), sid);
            static_shapes.push(sorted);
        }
    }
    visit_expr_children(expr, &mut |child| {
        collect_shapes_rec(child, static_shapes, by_fields);
    });
}

fn is_prime_var_in(spec: &CompiledSpec, expr: &HirExpr, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    match expr {
        HirExpr::Prime(inner, _) => is_state_var_in(spec, inner, depth + 1),
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            spec.ops.get(usize::from(op.0)).is_some_and(
                |d| matches!(&d.body, OpBody::Expr(b) if is_prime_var_in(spec, b, depth + 1)),
            )
        }
        _ => false,
    }
}

fn is_prime_var(spec: &CompiledSpec, expr: &HirExpr) -> bool {
    is_prime_var_in(spec, expr, 0)
}

fn compute_next_bind_flags(spec: &CompiledSpec, treat_overridable_as_binding: bool) -> Vec<bool> {
    let n_ops = spec.ops.len();
    let mut flags = vec![false; n_ops];
    for _ in 0..=n_ops {
        let mut changed = false;
        for (idx, op) in spec.ops.iter().enumerate() {
            if let OpBody::Expr(expr) = &op.body
                && !flags[idx]
                && expr_may_bind_next(spec, expr, &flags, treat_overridable_as_binding)
            {
                flags[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    flags
}

fn compute_init_bind_flags(spec: &CompiledSpec) -> Vec<bool> {
    let n_ops = spec.ops.len();
    let mut flags = vec![false; n_ops];
    for _ in 0..=n_ops {
        let mut changed = false;
        for (idx, op) in spec.ops.iter().enumerate() {
            if let OpBody::Expr(expr) = &op.body
                && !flags[idx]
                && expr_may_bind_init(spec, expr, &flags)
            {
                flags[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    flags
}

fn expr_may_bind_next(
    spec: &CompiledSpec,
    expr: &HirExpr,
    op_flags: &[bool],
    treat_overridable_as_binding: bool,
) -> bool {
    match expr {
        HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) | HirExpr::LocalCall { .. } => true,
        HirExpr::BinOp {
            op: BinOp::Eq | BinOp::In,
            lhs,
            rhs,
            ..
        } => is_prime_var(spec, lhs) || is_prime_var(spec, rhs),
        HirExpr::OpCall { op, args, .. } => {
            let idx = usize::from(op.0);
            spec.ops.get(idx).is_some_and(|d| {
                if treat_overridable_as_binding {
                    d.overridable
                } else {
                    matches!(d.body, OpBody::Constant(_))
                }
            }) || op_flags.get(idx).copied().unwrap_or(false)
                || args
                    .iter()
                    .any(|a| expr_may_bind_next(spec, a, op_flags, treat_overridable_as_binding))
        }
        HirExpr::OpRef { op, .. } => {
            let idx = usize::from(op.0);
            spec.ops.get(idx).is_some_and(|d| {
                if treat_overridable_as_binding {
                    d.overridable
                } else {
                    matches!(d.body, OpBody::Constant(_))
                }
            }) || op_flags.get(idx).copied().unwrap_or(false)
        }
        HirExpr::Lambda { body, .. }
        | HirExpr::Exists { body, .. }
        | HirExpr::FuncCtor { body, .. }
        | HirExpr::RecFunc { body, .. } => {
            expr_may_bind_next(spec, body, op_flags, treat_overridable_as_binding)
        }
        HirExpr::FuncApp { func, args, .. } => {
            expr_may_bind_next(spec, func, op_flags, treat_overridable_as_binding)
                || args
                    .iter()
                    .any(|a| expr_may_bind_next(spec, a, op_flags, treat_overridable_as_binding))
        }
        HirExpr::And(items, _) | HirExpr::Or(items, _) => items
            .iter()
            .any(|it| expr_may_bind_next(spec, it, op_flags, treat_overridable_as_binding)),
        HirExpr::If {
            then_br, else_br, ..
        } => {
            expr_may_bind_next(spec, then_br, op_flags, treat_overridable_as_binding)
                || expr_may_bind_next(spec, else_br, op_flags, treat_overridable_as_binding)
        }
        HirExpr::Implies(_, rhs, _) => {
            expr_may_bind_next(spec, rhs, op_flags, treat_overridable_as_binding)
        }
        HirExpr::Case { arms, other, .. } => {
            arms.iter()
                .any(|(_, b)| expr_may_bind_next(spec, b, op_flags, treat_overridable_as_binding))
                || other.as_ref().is_some_and(|o| {
                    expr_may_bind_next(spec, o, op_flags, treat_overridable_as_binding)
                })
        }
        HirExpr::Let { defs, body, .. } => {
            defs.iter()
                .any(|d| expr_may_bind_next(spec, &d.body, op_flags, treat_overridable_as_binding))
                || expr_may_bind_next(spec, body, op_flags, treat_overridable_as_binding)
        }
        _ => false,
    }
}

fn compute_op_called_as_value(spec: &CompiledSpec, can_bind_fast_act: &[bool]) -> Vec<bool> {
    let mut called = vec![false; spec.ops.len()];
    let mut changed = false;
    for assume in &spec.assumes {
        mark_ops_in_value_expr(&assume.expr, &mut called, &mut changed);
    }
    for op in &spec.ops {
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        if op.level == OpLevel::Action {
            mark_ops_in_action_spine(expr, can_bind_fast_act, &mut called, &mut changed);
        } else {
            mark_ops_in_value_expr(expr, &mut called, &mut changed);
        }
    }
    let mut expanded = vec![false; spec.ops.len()];
    while changed {
        changed = false;
        for (idx, op) in spec.ops.iter().enumerate() {
            if called[idx]
                && !expanded[idx]
                && op.level == OpLevel::Action
                && let OpBody::Expr(expr) = &op.body
            {
                expanded[idx] = true;
                mark_ops_in_value_expr(expr, &mut called, &mut changed);
            }
        }
    }
    called
}

fn mark_ops_in_value_expr(expr: &HirExpr, called: &mut [bool], changed: &mut bool) {
    match expr {
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } => {
            if let Some(slot) = called.get_mut(usize::from(op.0))
                && !*slot
            {
                *slot = true;
                *changed = true;
            }
        }
        _ => {}
    }
    visit_expr_children(expr, &mut |child| {
        mark_ops_in_value_expr(child, called, changed);
    });
}

fn mark_ops_in_action_spine(
    expr: &HirExpr,
    can_bind_fast_act: &[bool],
    called: &mut [bool],
    changed: &mut bool,
) {
    match expr {
        HirExpr::Or(items, _) | HirExpr::And(items, _) => {
            for it in items {
                mark_ops_in_action_spine(it, can_bind_fast_act, called, changed);
            }
        }
        HirExpr::Exists { binders, body, .. }
        | HirExpr::FuncCtor { binders, body, .. }
        | HirExpr::RecFunc { binders, body, .. } => {
            for b in binders {
                mark_ops_in_value_expr(&b.set, called, changed);
            }
            mark_ops_in_action_spine(body, can_bind_fast_act, called, changed);
        }
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            mark_ops_in_value_expr(cond, called, changed);
            mark_ops_in_action_spine(then_br, can_bind_fast_act, called, changed);
            mark_ops_in_action_spine(else_br, can_bind_fast_act, called, changed);
        }
        HirExpr::Implies(lhs, rhs, _) => {
            mark_ops_in_value_expr(lhs, called, changed);
            mark_ops_in_action_spine(rhs, can_bind_fast_act, called, changed);
        }
        HirExpr::Case { arms, other, .. } => {
            for (c, b) in arms {
                mark_ops_in_value_expr(c, called, changed);
                mark_ops_in_action_spine(b, can_bind_fast_act, called, changed);
            }
            if let Some(o) = other {
                mark_ops_in_action_spine(o, can_bind_fast_act, called, changed);
            }
        }
        HirExpr::Let { defs, body, .. } => {
            for d in defs {
                mark_ops_in_value_expr(&d.body, called, changed);
            }
            mark_ops_in_action_spine(body, can_bind_fast_act, called, changed);
        }
        HirExpr::FuncApp { func, args, .. } => {
            for a in args {
                mark_ops_in_value_expr(a, called, changed);
            }
            mark_ops_in_action_spine(func, can_bind_fast_act, called, changed);
        }
        HirExpr::OpCall { op, args, .. } => {
            let idx = usize::from(op.0);
            if !can_bind_fast_act.get(idx).copied().unwrap_or(false)
                && let Some(slot) = called.get_mut(idx)
                && !*slot
            {
                *slot = true;
                *changed = true;
            }
            for a in args {
                mark_ops_in_value_expr(a, called, changed);
            }
        }
        _ => mark_ops_in_value_expr(expr, called, changed),
    }
}

/// Counts total HIR AST nodes rooted at `expr`.
#[must_use]
pub fn expr_ast_size(expr: &HirExpr) -> usize {
    let mut count = 1usize;
    visit_expr_children(expr, &mut |child| {
        count += expr_ast_size(child);
    });
    count
}

/// Returns `true` when `expr` is statically guaranteed to produce an `i64` (unless it errors).
#[must_use]
pub fn is_guaranteed_int_expr(expr: &HirExpr) -> bool {
    match expr {
        HirExpr::Int(_)
        | HirExpr::UnaryOp {
            op: UnaryOp::Neg, ..
        }
        | HirExpr::BinOp {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow,
            ..
        } => true,
        HirExpr::Builtin {
            op: BuiltinOp::Len | BuiltinOp::Cardinality,
            args,
            ..
        } => args.len() == 1,
        _ => false,
    }
}

fn is_state_var_in(spec: &CompiledSpec, expr: &HirExpr, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    match expr {
        HirExpr::StateVar { .. } => true,
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            spec.ops.get(usize::from(op.0)).is_some_and(
                |d| matches!(&d.body, OpBody::Expr(b) if is_state_var_in(spec, b, depth + 1)),
            )
        }
        _ => false,
    }
}

fn is_state_var(spec: &CompiledSpec, expr: &HirExpr) -> bool {
    is_state_var_in(spec, expr, 0)
}

fn expr_may_bind_init(spec: &CompiledSpec, expr: &HirExpr, op_flags: &[bool]) -> bool {
    match expr {
        HirExpr::BinOp {
            op: BinOp::Eq | BinOp::In,
            lhs,
            rhs,
            ..
        } => is_state_var(spec, lhs) || is_state_var(spec, rhs),
        HirExpr::LocalCall { .. } => true,
        HirExpr::OpCall { op, args, .. } => {
            let idx = usize::from(op.0);
            spec.ops.get(idx).is_some_and(|d| d.overridable)
                || op_flags.get(idx).copied().unwrap_or(false)
                || args.iter().any(|a| expr_may_bind_init(spec, a, op_flags))
        }
        HirExpr::OpRef { op, .. } => {
            let idx = usize::from(op.0);
            spec.ops.get(idx).is_some_and(|d| d.overridable)
                || op_flags.get(idx).copied().unwrap_or(false)
        }
        HirExpr::Lambda { body, .. } | HirExpr::Exists { body, .. } => {
            expr_may_bind_init(spec, body, op_flags)
        }
        HirExpr::And(items, _) | HirExpr::Or(items, _) => items
            .iter()
            .any(|it| expr_may_bind_init(spec, it, op_flags)),
        HirExpr::If {
            then_br, else_br, ..
        } => {
            expr_may_bind_init(spec, then_br, op_flags)
                || expr_may_bind_init(spec, else_br, op_flags)
        }
        HirExpr::Implies(_, rhs, _) => expr_may_bind_init(spec, rhs, op_flags),
        HirExpr::Case { arms, other, .. } => {
            arms.iter()
                .any(|(_, b)| expr_may_bind_init(spec, b, op_flags))
                || other
                    .as_ref()
                    .is_some_and(|o| expr_may_bind_init(spec, o, op_flags))
        }
        HirExpr::Let { defs, body, .. } => {
            defs.iter()
                .any(|d| expr_may_bind_init(spec, &d.body, op_flags))
                || expr_may_bind_init(spec, body, op_flags)
        }
        _ => false,
    }
}

/// Returns `true` if `expr` contains any call or reference to `target_op`.
#[must_use]
pub fn expr_calls_op(expr: &HirExpr, target_op: OpId) -> bool {
    let mut found = match expr {
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } => *op == target_op,
        _ => false,
    };
    if !found {
        visit_expr_children(expr, &mut |child| {
            if !found && expr_calls_op(child, target_op) {
                found = true;
            }
        });
    }
    found
}

const fn is_expensive_builtin(op: BuiltinOp) -> bool {
    matches!(
        op,
        BuiltinOp::SelectSeq
            | BuiltinOp::SortSeq
            | BuiltinOp::Permutations
            | BuiltinOp::MapThenFoldSet
            | BuiltinOp::FoldSet
            | BuiltinOp::Quantify
            | BuiltinOp::KSubset
            | BuiltinOp::ChooseUnique
            | BuiltinOp::FoldBag
            | BuiltinOp::MapThenFoldBag
            | BuiltinOp::AntiFunction
            | BuiltinOp::FoldFunction
            | BuiltinOp::FoldFunctionOnSet
            | BuiltinOp::SetToSeq
            | BuiltinOp::SetToSeqs
            | BuiltinOp::SelectInSubSeq
            | BuiltinOp::SelectLastInSeq
            | BuiltinOp::SelectLastInSubSeq
            | BuiltinOp::RemoveFirstMatch
            | BuiltinOp::LongestCommonPrefix
            | BuiltinOp::FoldSeq
            | BuiltinOp::FoldLeft
            | BuiltinOp::FoldRight
            | BuiltinOp::FoldLeftDomain
            | BuiltinOp::FoldRightDomain
            | BuiltinOp::Suffixes
            | BuiltinOp::AllSubSeqs
            | BuiltinOp::ReplaceFirstSubSeq
            | BuiltinOp::ReplaceAllSubSeqs
            | BuiltinOp::RelationTransitiveClosure
            | BuiltinOp::CausalOrder
            | BuiltinOp::GraphsSimplePath
            | BuiltinOp::GraphsAreConnectedIn
            | BuiltinOp::GraphsIsStronglyConnected
            | BuiltinOp::UndirectedSimplePath
            | BuiltinOp::UndirectedAreConnectedIn
            | BuiltinOp::UndirectedConnectedComponents
            | BuiltinOp::AssertError
            | BuiltinOp::TLCCache
            | BuiltinOp::ToJson
            | BuiltinOp::ToJsonArray
            | BuiltinOp::ToJsonObject
            | BuiltinOp::JsonSerialize
            | BuiltinOp::JsonDeserialize
            | BuiltinOp::NdJsonSerialize
            | BuiltinOp::NdJsonDeserialize
            | BuiltinOp::ToCBOR
            | BuiltinOp::FromCBOR
            | BuiltinOp::CBORSerialize
            | BuiltinOp::CBORDeserialize
            | BuiltinOp::IOSerialize
            | BuiltinOp::IODeserialize
            | BuiltinOp::Serialize
            | BuiltinOp::Deserialize
            | BuiltinOp::IOExec
            | BuiltinOp::IOEnvExec
            | BuiltinOp::IOExecTemplate
            | BuiltinOp::IOEnvExecTemplate
            | BuiltinOp::IOEnv
            | BuiltinOp::CSVWrite
            | BuiltinOp::CSVWriteRecord
            | BuiltinOp::CSVRead
            | BuiltinOp::CSVRecords
            | BuiltinOp::SVGElemToString
            | BuiltinOp::NodesOfDirectedMultiGraph
            | BuiltinOp::DotDiGraph
            | BuiltinOp::ChiSquare
    )
}

fn expr_is_nontrivial(expr: &HirExpr) -> bool {
    let mut non_triv = matches!(
        expr,
        HirExpr::OpCall { .. }
            | HirExpr::LocalCall { .. }
            | HirExpr::Forall { .. }
            | HirExpr::Exists { .. }
            | HirExpr::Choose { .. }
            | HirExpr::SetFilter { .. }
            | HirExpr::SetMap { .. }
            | HirExpr::FuncCtor { .. }
            | HirExpr::RecFunc { .. }
            | HirExpr::BigUnion(_, _)
            | HirExpr::Subset(_, _)
            | HirExpr::Cross(_, _)
            | HirExpr::FuncSet { .. }
            | HirExpr::Enabled(_, _)
            | HirExpr::EnabledScope { .. }
            | HirExpr::ActionCompose(_, _, _)
    ) || matches!(expr, HirExpr::Builtin { op, .. } if is_expensive_builtin(*op));
    if !non_triv {
        visit_expr_children(expr, &mut |child| {
            if !non_triv && expr_is_nontrivial(child) {
                non_triv = true;
            }
        });
    }
    non_triv
}

/// Returns `true` if evaluating `expr` is expensive enough (contains quantifiers, comprehensions,
/// set builders, `Enabled`, `SelectSeq`/`SortSeq`/`Permutations`, or calls a recursive operator)
/// to justify per-state 1/2-argument `StateCache` memoization.
#[must_use]
pub fn expr_is_expensive_for_arg_memo(
    spec: &CompiledSpec,
    expr: &HirExpr,
    calls_self: &[bool],
) -> bool {
    let mut visited = HashSet::new();
    expr_is_expensive_rec(spec, expr, calls_self, &mut visited)
}

fn expr_is_expensive_rec(
    spec: &CompiledSpec,
    expr: &HirExpr,
    calls_self: &[bool],
    visited: &mut HashSet<OpId>,
) -> bool {
    let direct = matches!(
        expr,
        HirExpr::LocalCall { .. }
            | HirExpr::Forall { .. }
            | HirExpr::Exists { .. }
            | HirExpr::Choose { .. }
            | HirExpr::SetFilter { .. }
            | HirExpr::SetMap { .. }
            | HirExpr::FuncCtor { .. }
            | HirExpr::RecFunc { .. }
            | HirExpr::BigUnion(_, _)
            | HirExpr::Subset(_, _)
            | HirExpr::Cross(_, _)
            | HirExpr::FuncSet { .. }
            | HirExpr::Enabled(_, _)
            | HirExpr::EnabledScope { .. }
            | HirExpr::ActionCompose(_, _, _)
    ) || matches!(expr, HirExpr::Builtin { op, .. } if is_expensive_builtin(*op));
    if direct {
        return true;
    }
    if let HirExpr::OpCall { op, args, .. } = expr {
        let idx = usize::from(op.0);
        if calls_self.get(idx).copied().unwrap_or(false) {
            return true;
        }
        if args
            .iter()
            .any(|a| expr_is_expensive_rec(spec, a, calls_self, visited))
        {
            return true;
        }
        if visited.insert(*op)
            && let Some(def) = spec.ops.get(idx)
            && let OpBody::Expr(body) = &def.body
            && expr_is_expensive_rec(spec, body, calls_self, visited)
        {
            return true;
        }
        return false;
    }
    let mut hit = false;
    visit_expr_children(expr, &mut |child| {
        if !hit && expr_is_expensive_rec(spec, child, calls_self, visited) {
            hit = true;
        }
    });
    hit
}

fn expr_is_strict_tail_rec(expr: &HirExpr, self_op: OpId) -> bool {
    match expr {
        HirExpr::OpCall { op, args, .. } if *op == self_op => {
            args.iter().all(|a| !expr_calls_op(a, self_op))
        }
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            !expr_calls_op(cond, self_op)
                && expr_is_strict_tail_rec(then_br, self_op)
                && expr_is_strict_tail_rec(else_br, self_op)
        }
        HirExpr::Case { arms, other, .. } => {
            arms.iter()
                .all(|(c, b)| !expr_calls_op(c, self_op) && expr_is_strict_tail_rec(b, self_op))
                && other
                    .as_ref()
                    .is_some_and(|o| expr_is_strict_tail_rec(o, self_op))
        }
        HirExpr::Let { defs, body, .. } => {
            defs.iter().all(|d| !expr_calls_op(&d.body, self_op))
                && expr_is_strict_tail_rec(body, self_op)
        }
        _ => !expr_calls_op(expr, self_op),
    }
}

fn classify_rec_loop(self_op: OpId, expr: &HirExpr) -> Option<RecLoopKind<'_>> {
    if expr_is_strict_tail_rec(expr, self_op) {
        return Some(RecLoopKind::Tail);
    }

    if let HirExpr::If {
        cond,
        then_br,
        else_br,
        ..
    } = expr
        && !expr_calls_op(cond, self_op)
        && !expr_calls_op(then_br, self_op)
    {
        if let HirExpr::BinOp {
            op: BinOp::Union,
            lhs,
            rhs,
            ..
        } = else_br.as_ref()
            && let HirExpr::OpCall { op, args, .. } = rhs.as_ref()
            && *op == self_op
            && !expr_calls_op(lhs, self_op)
            && args.iter().all(|a| !expr_calls_op(a, self_op))
        {
            return Some(RecLoopKind::UnionAccum {
                cond,
                base: then_br,
                step: lhs,
                call_args: args,
            });
        }

        if let HirExpr::BinOp {
            op: BinOp::Concat,
            lhs,
            rhs,
            ..
        } = else_br.as_ref()
            && let HirExpr::OpCall { op, args, .. } = rhs.as_ref()
            && *op == self_op
            && !expr_calls_op(lhs, self_op)
            && args.iter().all(|a| !expr_calls_op(a, self_op))
        {
            return Some(RecLoopKind::SeqConcatAccum {
                prefix: lhs,
                cond,
                base: then_br,
                call_args: args,
                always_eval_prefix: false,
            });
        }
    }

    if let HirExpr::BinOp {
        op: BinOp::Concat,
        lhs,
        rhs,
        ..
    } = expr
        && !expr_calls_op(lhs, self_op)
        && let HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } = rhs.as_ref()
        && !expr_calls_op(cond, self_op)
        && !expr_calls_op(then_br, self_op)
        && let HirExpr::OpCall { op, args, .. } = else_br.as_ref()
        && *op == self_op
        && args.iter().all(|a| !expr_calls_op(a, self_op))
    {
        return Some(RecLoopKind::SeqConcatAccum {
            prefix: lhs,
            cond,
            base: then_br,
            call_args: args,
            always_eval_prefix: true,
        });
    }

    None
}

/// Detects constant `SetEnum` of small integers (`0..64`) or strings (`StrId < 64`).
#[must_use]
pub fn try_const_small_set(expr: &HirExpr) -> Option<SmallSetConst> {
    let HirExpr::SetEnum(items, _) = expr else {
        return None;
    };
    if items.is_empty() {
        return Some(SmallSetConst::IntMask(0));
    }
    if items
        .iter()
        .all(|e| matches!(e, HirExpr::Int(n) if (0..64).contains(n)))
    {
        let mut mask = 0u64;
        for e in items {
            if let HirExpr::Int(n) = e
                && let Ok(bit) = u32::try_from(*n)
            {
                mask |= 1u64 << bit;
            }
        }
        return Some(SmallSetConst::IntMask(mask));
    }
    if items
        .iter()
        .all(|e| matches!(e, HirExpr::Str(s) if s.0 < 64))
    {
        let mut mask = 0u64;
        for e in items {
            if let HirExpr::Str(s) = e {
                mask |= 1u64 << u32::from(s.0);
            }
        }
        return Some(SmallSetConst::StrMask(mask));
    }
    None
}

/// Detects singleton-set `CHOOSE` idioms (`ApplyAll`, `WriterFold`).
#[must_use]
pub fn try_singleton_choose<'a>(
    binder: &'a Binder,
    body: &'a HirExpr,
) -> Option<SingletonChoose<'a>> {
    match &*binder.set {
        HirExpr::SetEnum(items, _) if items.len() == 1 => Some(SingletonChoose::Direct {
            binder_pat: &binder.pattern,
            elem: &items[0],
            pred: body,
        }),
        HirExpr::SetMap {
            expr: map_expr,
            binders,
            ..
        } if binders.len() == 1 => {
            if let HirExpr::SetEnum(items, _) = &*binders[0].set
                && items.len() == 1
            {
                Some(SingletonChoose::Mapped {
                    outer_pat: &binder.pattern,
                    inner_pat: &binders[0].pattern,
                    init_expr: &items[0],
                    map_expr,
                    pred: body,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Detects `CHOOSE x \in S : [guard(x) /\] \A y \in S : [guard(y) =>] key(y) <= key(x)` (or `>=`).
#[cfg(test)]
#[must_use]
pub fn try_argmax_choose<'a>(binder: &'a Binder, body: &'a HirExpr) -> Option<ArgExtremum<'a>> {
    try_argmax_choose_inner(None, &[], binder, body)
}

/// Spec-aware variant of [`try_argmax_choose`] that also rejects transitive side-effectful,
/// overridable, or higher-level `OpCall`/`Const` references inside `guard`/`key`/`set`.
#[must_use]
pub fn try_argmax_choose_with_spec<'a>(
    spec: &CompiledSpec,
    op_static_side_effect: &[bool],
    binder: &'a Binder,
    body: &'a HirExpr,
) -> Option<ArgExtremum<'a>> {
    try_argmax_choose_inner(Some(spec), op_static_side_effect, binder, body)
}

fn try_argmax_choose_inner<'a>(
    spec: Option<&CompiledSpec>,
    op_fx: &[bool],
    binder: &'a Binder,
    body: &'a HirExpr,
) -> Option<ArgExtremum<'a>> {
    let BinderPattern::Single(x_local) = binder.pattern else {
        return None;
    };
    if expr_has_any_side_effect_or_prime_with_spec(spec, op_fx, &binder.set)
        || expr_has_any_side_effect_or_prime_with_spec(spec, op_fx, body)
    {
        return None;
    }

    let (guard_opt, forall_expr): (Option<&'a HirExpr>, &'a HirExpr) = match body {
        HirExpr::Forall { .. } => (None, body),
        HirExpr::And(items, _) if items.len() == 2 => {
            if matches!(items[1], HirExpr::Forall { .. }) {
                (Some(&items[0]), &items[1])
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let HirExpr::Forall {
        binders: f_binders,
        body: f_body,
        ..
    } = forall_expr
    else {
        return None;
    };
    if f_binders.len() != 1 {
        return None;
    }
    let BinderPattern::Single(y_local) = f_binders[0].pattern else {
        return None;
    };
    if x_local == y_local || !hir_structurally_eq(&binder.set, &f_binders[0].set) {
        return None;
    }

    let cmp_expr: &'a HirExpr = match (guard_opt, f_body.as_ref()) {
        (None, cmp) => cmp,
        (Some(gx), HirExpr::Implies(gy, cmp, _)) => {
            if !hir_alpha_eq(gx, x_local, gy, y_local) {
                return None;
            }
            cmp
        }
        (Some(_), _) => return None,
    };

    let HirExpr::BinOp { op, lhs, rhs, .. } = cmp_expr else {
        return None;
    };
    let (find_max, key_x, key_y): (bool, &'a HirExpr, &'a HirExpr) = match op {
        BinOp::Le => {
            if !expr_mentions_local(rhs, y_local) && !expr_mentions_local(lhs, x_local) {
                (true, rhs, lhs)
            } else if !expr_mentions_local(lhs, y_local) && !expr_mentions_local(rhs, x_local) {
                (false, lhs, rhs)
            } else {
                return None;
            }
        }
        BinOp::Ge => {
            if !expr_mentions_local(lhs, y_local) && !expr_mentions_local(rhs, x_local) {
                (true, lhs, rhs)
            } else if !expr_mentions_local(rhs, y_local) && !expr_mentions_local(lhs, x_local) {
                (false, rhs, lhs)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    if !hir_alpha_eq(key_x, x_local, key_y, y_local) {
        return None;
    }

    Some(ArgExtremum {
        x_local,
        set: &binder.set,
        guard: guard_opt,
        key: key_x,
        find_max,
    })
}

/// Finds maximal non-trivial pure subexpressions inside `body` independent of `loop_locals`
/// for sound lazy-once LICM (`let mut _hoist_k: Option<AVal<'a>> = None;`).
#[must_use]
pub fn find_licm_hoists<'a>(body: &'a HirExpr, loop_locals: &HashSet<LocalId>) -> Vec<&'a HirExpr> {
    let mut inner_locals = loop_locals.clone();
    let mut hoists = Vec::new();
    collect_licm_rec(body, &mut inner_locals, &mut hoists);
    hoists
}

#[allow(clippy::too_many_lines)]
fn collect_licm_rec<'a>(
    expr: &'a HirExpr,
    hidden_locals: &mut HashSet<LocalId>,
    out: &mut Vec<&'a HirExpr>,
) {
    if is_hoist_worth(expr) && is_pure_hoistable(expr, hidden_locals) {
        out.push(expr);
        return;
    }
    match expr {
        HirExpr::Let { defs, body, .. } => {
            let mut added = Vec::with_capacity(defs.len());
            for d in defs {
                if hidden_locals.insert(d.local) {
                    added.push(d.local);
                }
            }
            for d in defs {
                if d.params.is_empty() {
                    collect_licm_rec(&d.body, hidden_locals, out);
                }
            }
            collect_licm_rec(body, hidden_locals, out);
            for l in added {
                hidden_locals.remove(&l);
            }
        }
        HirExpr::Forall { binders, body, .. }
        | HirExpr::Exists { binders, body, .. }
        | HirExpr::SetMap {
            binders,
            expr: body,
            ..
        }
        | HirExpr::FuncCtor { binders, body, .. } => {
            let mut added = Vec::new();
            for b in binders {
                collect_licm_rec(&b.set, hidden_locals, out);
                insert_pattern_locals(&b.pattern, hidden_locals, &mut added);
            }
            collect_licm_rec(body, hidden_locals, out);
            for l in added {
                hidden_locals.remove(&l);
            }
        }
        HirExpr::RecFunc {
            self_local,
            binders,
            body,
            ..
        } => {
            let mut added = Vec::new();
            for b in binders {
                collect_licm_rec(&b.set, hidden_locals, out);
                insert_pattern_locals(&b.pattern, hidden_locals, &mut added);
            }
            if hidden_locals.insert(*self_local) {
                added.push(*self_local);
            }
            collect_licm_rec(body, hidden_locals, out);
            for l in added {
                hidden_locals.remove(&l);
            }
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            collect_licm_rec(&binder.set, hidden_locals, out);
            let mut added = Vec::new();
            insert_pattern_locals(&binder.pattern, hidden_locals, &mut added);
            collect_licm_rec(body, hidden_locals, out);
            for l in added {
                hidden_locals.remove(&l);
            }
        }
        HirExpr::Lambda { params, body, .. } => {
            let mut added = Vec::new();
            for &p in params {
                if hidden_locals.insert(p) {
                    added.push(p);
                }
            }
            collect_licm_rec(body, hidden_locals, out);
            for l in added {
                hidden_locals.remove(&l);
            }
        }
        HirExpr::Except { base, updates, .. } => {
            collect_licm_rec(base, hidden_locals, out);
            for u in updates {
                for s in &u.path {
                    if let ExceptStep::Index(es) = s {
                        for e in es {
                            collect_licm_rec(e, hidden_locals, out);
                        }
                    }
                }
                let added = hidden_locals.insert(u.at_local);
                collect_licm_rec(&u.value, hidden_locals, out);
                if added {
                    hidden_locals.remove(&u.at_local);
                }
            }
        }
        HirExpr::BinOp {
            op: BinOp::In | BinOp::NotIn,
            lhs,
            rhs,
            ..
        } if matches!(rhs.as_ref(), HirExpr::Domain(..)) => {
            collect_licm_rec(lhs, hidden_locals, out);
            if let HirExpr::Domain(f, _) = rhs.as_ref() {
                collect_licm_rec(f, hidden_locals, out);
            }
        }
        HirExpr::Prime(_, _)
        | HirExpr::Unchanged(_, _)
        | HirExpr::Enabled(_, _)
        | HirExpr::EnabledScope { .. }
        | HirExpr::ActionCompose(_, _, _) => {}
        _ => visit_expr_children(expr, &mut |child| {
            collect_licm_rec(child, hidden_locals, out);
        }),
    }
}

fn insert_pattern_locals(
    pat: &BinderPattern,
    hidden: &mut HashSet<LocalId>,
    added: &mut Vec<LocalId>,
) {
    match pat {
        BinderPattern::Single(id) => {
            if hidden.insert(*id) {
                added.push(*id);
            }
        }
        BinderPattern::Tuple(ids) => {
            for &id in ids {
                if hidden.insert(id) {
                    added.push(id);
                }
            }
        }
        BinderPattern::NestedTuple(pats) => {
            for sub in pats {
                insert_pattern_locals(sub, hidden, added);
            }
        }
    }
}

fn is_hoist_worth(expr: &HirExpr) -> bool {
    matches!(
        expr,
        HirExpr::OpCall { .. }
            | HirExpr::Forall { .. }
            | HirExpr::Exists { .. }
            | HirExpr::Choose { .. }
            | HirExpr::SetFilter { .. }
            | HirExpr::SetMap { .. }
            | HirExpr::FuncCtor { .. }
            | HirExpr::RecFunc { .. }
            | HirExpr::BigUnion(_, _)
            | HirExpr::Subset(_, _)
            | HirExpr::Cross(_, _)
            | HirExpr::Domain(_, _)
    ) || matches!(expr, HirExpr::Builtin { op, .. } if is_expensive_builtin(*op))
}

fn is_pure_hoistable(expr: &HirExpr, forbidden: &HashSet<LocalId>) -> bool {
    let mut locally_bound = HashSet::new();
    is_pure_hoistable_rec(expr, forbidden, &mut locally_bound)
}

#[allow(clippy::too_many_lines)]
fn is_pure_hoistable_rec(
    expr: &HirExpr,
    forbidden: &HashSet<LocalId>,
    internal: &mut HashSet<LocalId>,
) -> bool {
    match expr {
        HirExpr::LocalVar { local, .. } => {
            if forbidden.contains(local) && !internal.contains(local) {
                return false;
            }
        }
        HirExpr::Prime(_, _)
        | HirExpr::Unchanged(_, _)
        | HirExpr::Enabled(_, _)
        | HirExpr::EnabledScope { .. }
        | HirExpr::LocalCall { .. }
        | HirExpr::OpRef { .. }
        | HirExpr::Lambda { .. }
        | HirExpr::RecFunc { .. }
        | HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::WhilePlus(_, _, _)
        | HirExpr::TempForall { .. }
        | HirExpr::TempExists { .. }
        | HirExpr::ActionCompose(_, _, _)
        | HirExpr::Real(_, _)
        | HirExpr::Unbounded(_)
        | HirExpr::BoxAction { .. }
        | HirExpr::AngleAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. }
        | HirExpr::Builtin {
            op:
                BuiltinOp::Print
                | BuiltinOp::PrintT
                | BuiltinOp::Assert
                | BuiltinOp::AssertEq
                | BuiltinOp::AssertError
                | BuiltinOp::TLCModelValue
                | BuiltinOp::RandomElement
                | BuiltinOp::RandomSubset
                | BuiltinOp::RandomSetOfSubsets
                | BuiltinOp::TestRandomSetOfSubsets
                | BuiltinOp::JavaTime
                | BuiltinOp::TLCEval
                | BuiltinOp::TLCDefer
                | BuiltinOp::ToolboxTETrace
                | BuiltinOp::ToolboxTEPosition
                | BuiltinOp::TLCGet
                | BuiltinOp::TLCSet
                | BuiltinOp::TLCGetOrDefault
                | BuiltinOp::Trace
                | BuiltinOp::CounterExample
                | BuiltinOp::PickSuccessor
                | BuiltinOp::TLCCache
                | BuiltinOp::JsonSerialize
                | BuiltinOp::JsonDeserialize
                | BuiltinOp::NdJsonSerialize
                | BuiltinOp::NdJsonDeserialize
                | BuiltinOp::CBORSerialize
                | BuiltinOp::CBORDeserialize
                | BuiltinOp::FromCBOR
                | BuiltinOp::DotDiGraph
                | BuiltinOp::IOSerialize
                | BuiltinOp::IODeserialize
                | BuiltinOp::Serialize
                | BuiltinOp::Deserialize
                | BuiltinOp::IOExec
                | BuiltinOp::IOEnvExec
                | BuiltinOp::IOExecTemplate
                | BuiltinOp::IOEnvExecTemplate
                | BuiltinOp::IOEnv
                | BuiltinOp::CSVWrite
                | BuiltinOp::CSVWriteRecord
                | BuiltinOp::CSVRead
                | BuiltinOp::CSVRecords,
            ..
        } => return false,
        _ => {}
    }

    match expr {
        HirExpr::Let { defs, body, .. } => {
            let mut added = Vec::new();
            for d in defs {
                if !d.params.is_empty() || !is_pure_hoistable_rec(&d.body, forbidden, internal) {
                    for l in added {
                        internal.remove(&l);
                    }
                    return false;
                }
                if internal.insert(d.local) {
                    added.push(d.local);
                }
            }
            let ok = is_pure_hoistable_rec(body, forbidden, internal);
            for l in added {
                internal.remove(&l);
            }
            ok
        }
        HirExpr::Forall { binders, body, .. }
        | HirExpr::Exists { binders, body, .. }
        | HirExpr::SetMap {
            binders,
            expr: body,
            ..
        }
        | HirExpr::FuncCtor { binders, body, .. } => {
            let mut added = Vec::new();
            for b in binders {
                if !is_pure_hoistable_rec(&b.set, forbidden, internal) {
                    for l in added {
                        internal.remove(&l);
                    }
                    return false;
                }
                insert_pattern_locals(&b.pattern, internal, &mut added);
            }
            let ok = is_pure_hoistable_rec(body, forbidden, internal);
            for l in added {
                internal.remove(&l);
            }
            ok
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            if !is_pure_hoistable_rec(&binder.set, forbidden, internal) {
                return false;
            }
            let mut added = Vec::new();
            insert_pattern_locals(&binder.pattern, internal, &mut added);
            let ok = is_pure_hoistable_rec(body, forbidden, internal);
            for l in added {
                internal.remove(&l);
            }
            ok
        }
        _ => {
            let mut ok = true;
            visit_expr_children(expr, &mut |child| {
                if ok && !is_pure_hoistable_rec(child, forbidden, internal) {
                    ok = false;
                }
            });
            ok
        }
    }
}

fn expr_has_any_side_effect_or_prime_with_spec(
    spec: Option<&CompiledSpec>,
    op_fx: &[bool],
    expr: &HirExpr,
) -> bool {
    let mut bad = match expr {
        HirExpr::Prime(_, _)
        | HirExpr::Unchanged(_, _)
        | HirExpr::Enabled(_, _)
        | HirExpr::EnabledScope { .. }
        | HirExpr::Const { .. }
        | HirExpr::OpRef { .. }
        | HirExpr::LocalCall { .. }
        | HirExpr::Builtin {
            op:
                BuiltinOp::Print
                | BuiltinOp::PrintT
                | BuiltinOp::Assert
                | BuiltinOp::AssertEq
                | BuiltinOp::AssertError
                | BuiltinOp::TLCModelValue
                | BuiltinOp::RandomElement
                | BuiltinOp::RandomSubset
                | BuiltinOp::RandomSetOfSubsets
                | BuiltinOp::TestRandomSetOfSubsets
                | BuiltinOp::JavaTime
                | BuiltinOp::TLCEval
                | BuiltinOp::TLCDefer
                | BuiltinOp::ToolboxTETrace
                | BuiltinOp::ToolboxTEPosition
                | BuiltinOp::TLCGet
                | BuiltinOp::TLCSet
                | BuiltinOp::TLCGetOrDefault
                | BuiltinOp::Trace
                | BuiltinOp::CounterExample
                | BuiltinOp::PickSuccessor
                | BuiltinOp::TLCCache
                | BuiltinOp::JsonSerialize
                | BuiltinOp::JsonDeserialize
                | BuiltinOp::NdJsonSerialize
                | BuiltinOp::NdJsonDeserialize
                | BuiltinOp::CBORSerialize
                | BuiltinOp::CBORDeserialize
                | BuiltinOp::FromCBOR
                | BuiltinOp::DotDiGraph
                | BuiltinOp::IOSerialize
                | BuiltinOp::IODeserialize
                | BuiltinOp::Serialize
                | BuiltinOp::Deserialize
                | BuiltinOp::IOExec
                | BuiltinOp::IOEnvExec
                | BuiltinOp::IOExecTemplate
                | BuiltinOp::IOEnvExecTemplate
                | BuiltinOp::IOEnv
                | BuiltinOp::CSVWrite
                | BuiltinOp::CSVWriteRecord
                | BuiltinOp::CSVRead
                | BuiltinOp::CSVRecords,
            ..
        } => true,
        HirExpr::OpCall { op, .. } => match spec {
            Some(s) => {
                let d = s.op(*op);
                d.overridable
                    || d.level > OpLevel::State
                    || op_fx.get(usize::from(op.0)).copied().unwrap_or(true)
            }
            None => true,
        },
        _ => false,
    };
    if !bad {
        visit_expr_children(expr, &mut |c| {
            if !bad && expr_has_any_side_effect_or_prime_with_spec(spec, op_fx, c) {
                bad = true;
            }
        });
    }
    bad
}

fn expr_has_direct_side_effect_opt(expr: &HirExpr) -> bool {
    let mut bad = matches!(
        expr,
        HirExpr::Builtin {
            op: BuiltinOp::Print
                | BuiltinOp::PrintT
                | BuiltinOp::Assert
                | BuiltinOp::AssertEq
                | BuiltinOp::AssertError
                | BuiltinOp::TLCModelValue
                | BuiltinOp::RandomElement
                | BuiltinOp::RandomSubset
                | BuiltinOp::RandomSetOfSubsets
                | BuiltinOp::TestRandomSetOfSubsets
                | BuiltinOp::JavaTime
                | BuiltinOp::TLCEval
                | BuiltinOp::TLCDefer
                | BuiltinOp::ToolboxTETrace
                | BuiltinOp::ToolboxTEPosition
                | BuiltinOp::TLCGet
                | BuiltinOp::TLCSet
                | BuiltinOp::TLCGetOrDefault
                | BuiltinOp::Trace
                | BuiltinOp::CounterExample
                | BuiltinOp::PickSuccessor
                | BuiltinOp::TLCCache
                | BuiltinOp::JsonSerialize
                | BuiltinOp::JsonDeserialize
                | BuiltinOp::NdJsonSerialize
                | BuiltinOp::NdJsonDeserialize
                | BuiltinOp::CBORSerialize
                | BuiltinOp::CBORDeserialize
                | BuiltinOp::FromCBOR
                | BuiltinOp::DotDiGraph
                | BuiltinOp::IOSerialize
                | BuiltinOp::IODeserialize
                | BuiltinOp::Serialize
                | BuiltinOp::Deserialize
                | BuiltinOp::IOExec
                | BuiltinOp::IOEnvExec
                | BuiltinOp::IOExecTemplate
                | BuiltinOp::IOEnvExecTemplate
                | BuiltinOp::IOEnv
                | BuiltinOp::CSVWrite
                | BuiltinOp::CSVWriteRecord
                | BuiltinOp::CSVRead
                | BuiltinOp::CSVRecords,
            ..
        }
    );
    if !bad {
        visit_expr_children(expr, &mut |c| {
            if !bad && expr_has_direct_side_effect_opt(c) {
                bad = true;
            }
        });
    }
    bad
}

pub(crate) fn pattern_binds_local(pat: &BinderPattern, target: LocalId) -> bool {
    match pat {
        BinderPattern::Single(id) => id.0 == target.0,
        BinderPattern::Tuple(ids) => {
            let mut i = 0;
            while i < ids.len() {
                if ids[i].0 == target.0 {
                    return true;
                }
                i += 1;
            }
            false
        }
        BinderPattern::NestedTuple(pats) => pats.iter().any(|sub| pattern_binds_local(sub, target)),
    }
}

/// Shadow-aware check for whether free occurrences of `target` appear inside `expr`.
#[must_use]
pub fn expr_uses_local(expr: &HirExpr, target: LocalId) -> bool {
    expr.uses_local(target)
}

/// Extracts a pure, side-effect-free function reference for `(key, val)` loop substitution,
/// including 1-parameter first-order `OpCall(Op, LocalVar)` expressions using static spec and
/// side-effect metadata (runtime overrides remain guarded by callers with
/// `ctx.resolve_op(op) == op && ctx.can_memo_arg(op, false)`).
#[must_use]
pub fn extract_pure_func_key_with_spec(
    spec: &CompiledSpec,
    op_static_side_effect: &[bool],
    expr: &HirExpr,
) -> Option<PureFuncKey> {
    match expr {
        HirExpr::StateVar { var, .. } => Some(PureFuncKey::StateVar(*var)),
        HirExpr::Prime(inner, _) => match inner.as_ref() {
            HirExpr::StateVar { var, .. } => Some(PureFuncKey::PrimeStateVar(*var)),
            _ => None,
        },
        HirExpr::LocalVar { local, .. } => Some(PureFuncKey::LocalVar(*local)),
        HirExpr::FieldAccess { record, field, .. } => match record.as_ref() {
            HirExpr::StateVar { var, .. } => Some(PureFuncKey::StateVarField(*var, *field)),
            HirExpr::LocalVar { local, .. } => Some(PureFuncKey::LocalVarField(*local, *field)),
            _ => None,
        },
        HirExpr::FuncApp { func, args, .. } => {
            if args.len() == 1
                && let HirExpr::StateVar { var, .. } = func.as_ref()
                && let HirExpr::LocalVar { local, .. } = &args[0]
            {
                Some(PureFuncKey::StateVarAppLocal(*var, *local))
            } else {
                None
            }
        }
        HirExpr::OpCall { op, args, .. } => {
            if args.len() == 1
                && let HirExpr::LocalVar { local, .. } = &args[0]
            {
                let def = spec.op(*op);
                let has_side_fx = op_static_side_effect
                    .get(usize::from(op.0))
                    .copied()
                    .unwrap_or(true);
                if def.params.len() == 1
                    && def.params[0].arity == 0
                    && def.level <= OpLevel::State
                    && !def.is_recursive
                    && !has_side_fx
                {
                    return Some(PureFuncKey::PureOp1Local(*op, *local));
                }
            }
            None
        }
        _ => None,
    }
}

const fn is_local_var(expr: &HirExpr, id: LocalId) -> bool {
    matches!(expr, HirExpr::LocalVar { local, .. } if local.0 == id.0)
}

fn match_domain_func_app(expr: &HirExpr, x: LocalId) -> Option<&HirExpr> {
    let HirExpr::FuncApp { func, args, .. } = expr else {
        return None;
    };
    if args.len() == 1 && is_local_var(&args[0], x) {
        Some(func)
    } else {
        None
    }
}

/// Detects `[x \in DOMAIN f \cup {k} |-> IF x = k THEN v ELSE f[x]]` (`With(f, k, v)`) and
/// symmetric operand orders.
#[must_use]
pub fn try_func_with(expr: &HirExpr) -> Option<FuncWithMatch<'_>> {
    let HirExpr::FuncCtor { binders, body, .. } = expr else {
        return None;
    };
    if binders.len() != 1 {
        return None;
    }
    let BinderPattern::Single(x) = binders[0].pattern else {
        return None;
    };
    let HirExpr::BinOp {
        op: BinOp::Union,
        lhs: ul,
        rhs: ur,
        ..
    } = binders[0].set.as_ref()
    else {
        return None;
    };
    let (func_dom, key_set, func_first) = match (ul.as_ref(), ur.as_ref()) {
        (HirExpr::Domain(f, _), HirExpr::SetEnum(items, _)) if items.len() == 1 => {
            (f.as_ref(), &items[0], true)
        }
        (HirExpr::SetEnum(items, _), HirExpr::Domain(f, _)) if items.len() == 1 => {
            (f.as_ref(), &items[0], false)
        }
        _ => return None,
    };
    let HirExpr::If {
        cond,
        then_br,
        else_br,
        ..
    } = body.as_ref()
    else {
        return None;
    };
    let HirExpr::BinOp { op, lhs, rhs, .. } = cond.as_ref() else {
        return None;
    };
    let key_cond = match (lhs.as_ref(), rhs.as_ref()) {
        (l, r) if is_local_var(l, x) => r,
        (l, r) if is_local_var(r, x) => l,
        _ => return None,
    };
    let (val, func_app_expr) = match op {
        BinOp::Eq => (then_br.as_ref(), else_br.as_ref()),
        BinOp::Neq => (else_br.as_ref(), then_br.as_ref()),
        _ => return None,
    };
    let func_app = match_domain_func_app(func_app_expr, x)?;
    if !hir_structurally_eq(func_dom, func_app)
        || !hir_structurally_eq(key_set, key_cond)
        || expr_uses_local(func_dom, x)
        || expr_uses_local(key_set, x)
        || expr_uses_local(val, x)
        || expr_has_direct_side_effect_opt(func_dom)
        || expr_has_direct_side_effect_opt(key_set)
    {
        return None;
    }
    Some(FuncWithMatch {
        func: func_dom,
        key: key_set,
        val,
        func_first,
    })
}

/// Detects `[x \in DOMAIN f \ ks |-> f[x]]` (`Without(f, ks)`).
#[must_use]
pub fn try_func_without(expr: &HirExpr) -> Option<FuncWithoutMatch<'_>> {
    let HirExpr::FuncCtor { binders, body, .. } = expr else {
        return None;
    };
    if binders.len() != 1 {
        return None;
    }
    let BinderPattern::Single(x) = binders[0].pattern else {
        return None;
    };
    let HirExpr::BinOp {
        op: BinOp::SetDiff,
        lhs,
        rhs: keys_set,
        ..
    } = binders[0].set.as_ref()
    else {
        return None;
    };
    let HirExpr::Domain(func_dom, _) = lhs.as_ref() else {
        return None;
    };
    let func_app = match_domain_func_app(body, x)?;
    if !hir_structurally_eq(func_dom, func_app)
        || expr_uses_local(func_dom, x)
        || expr_uses_local(keys_set, x)
        || expr_has_direct_side_effect_opt(func_dom)
        || expr_has_direct_side_effect_opt(keys_set)
    {
        return None;
    }
    Some(FuncWithoutMatch {
        func: func_dom,
        keys_set,
    })
}

/// Returns `true` if `expr` contains division, modulo, side effects, `CHOOSE`, sequence
/// indexing helpers (`Head`/`Tail`/`SubSeq`), or `CASE` that can raise evaluation errors or
/// alter short-circuit semantics when `SetFilter` evaluation is fused with an outer loop.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn expr_can_div_mod_or_side_fx(expr: &HirExpr) -> bool {
    let mut bad = matches!(
        expr,
        HirExpr::Choose { .. }
            | HirExpr::Case { .. }
            | HirExpr::BinOp {
                op: BinOp::IntDiv | BinOp::Mod | BinOp::RealDiv,
                ..
            }
            | HirExpr::Builtin {
                op: BuiltinOp::Print
                    | BuiltinOp::PrintT
                    | BuiltinOp::Assert
                    | BuiltinOp::RandomElement
                    | BuiltinOp::RandomSubset
                    | BuiltinOp::RandomSetOfSubsets
                    | BuiltinOp::TestRandomSetOfSubsets
                    | BuiltinOp::JavaTime
                    | BuiltinOp::TLCEval
                    | BuiltinOp::TLCFP
                    | BuiltinOp::TLCDefer
                    | BuiltinOp::ToolboxTETrace
                    | BuiltinOp::ToolboxTEPosition
                    | BuiltinOp::TLCGet
                    | BuiltinOp::TLCSet
                    | BuiltinOp::Head
                    | BuiltinOp::Tail
                    | BuiltinOp::SubSeq
                    | BuiltinOp::InsertAt
                    | BuiltinOp::Warshall
                    | BuiltinOp::IsABag
                    | BuiltinOp::BagToSet
                    | BuiltinOp::SetToBag
                    | BuiltinOp::BagIn
                    | BuiltinOp::CopiesIn
                    | BuiltinOp::BagAdd
                    | BuiltinOp::BagSub
                    | BuiltinOp::BagLeq
                    | BuiltinOp::BagUnion
                    | BuiltinOp::SubBag
                    | BuiltinOp::BagOfAll
                    | BuiltinOp::BagCardinality
                    | BuiltinOp::MapThenFoldSet
                    | BuiltinOp::FoldSet
                    | BuiltinOp::Quantify
                    | BuiltinOp::KSubset
                    | BuiltinOp::ChooseUnique
                    | BuiltinOp::FoldBag
                    | BuiltinOp::MapThenFoldBag
                    | BuiltinOp::IsInjective
                    | BuiltinOp::AntiFunction
                    | BuiltinOp::FoldFunction
                    | BuiltinOp::FoldFunctionOnSet
                    | BuiltinOp::SetToSeq
                    | BuiltinOp::SetToSeqs
                    | BuiltinOp::Contains
                    | BuiltinOp::SelectInSubSeq
                    | BuiltinOp::SelectLastInSeq
                    | BuiltinOp::SelectLastInSubSeq
                    | BuiltinOp::RemoveFirst
                    | BuiltinOp::RemoveFirstMatch
                    | BuiltinOp::IsPrefix
                    | BuiltinOp::IsStrictPrefix
                    | BuiltinOp::IsSuffix
                    | BuiltinOp::IsStrictSuffix
                    | BuiltinOp::LongestCommonPrefix
                    | BuiltinOp::FoldSeq
                    | BuiltinOp::FoldLeft
                    | BuiltinOp::FoldRight
                    | BuiltinOp::FoldLeftDomain
                    | BuiltinOp::FoldRightDomain
                    | BuiltinOp::Suffixes
                    | BuiltinOp::AllSubSeqs
                    | BuiltinOp::ReplaceFirstSubSeq
                    | BuiltinOp::ReplaceAllSubSeqs
                    | BuiltinOp::RelationTransitiveClosure
                    | BuiltinOp::BitwiseAnd
                    | BuiltinOp::BitwiseOr
                    | BuiltinOp::BitwiseXor
                    | BuiltinOp::BitwiseNot
                    | BuiltinOp::BitwiseShiftR
                    | BuiltinOp::CombinatoricsChoose
                    | BuiltinOp::DyadicReduce
                    | BuiltinOp::CausalOrder
                    | BuiltinOp::GraphsSimplePath
                    | BuiltinOp::GraphsAreConnectedIn
                    | BuiltinOp::GraphsIsStronglyConnected
                    | BuiltinOp::UndirectedSimplePath
                    | BuiltinOp::UndirectedAreConnectedIn
                    | BuiltinOp::UndirectedConnectedComponents
                    | BuiltinOp::AssertEq
                    | BuiltinOp::AssertError
                    | BuiltinOp::TLCNoOp
                    | BuiltinOp::TLCModelValue
                    | BuiltinOp::TLCGetOrDefault
                    | BuiltinOp::Trace
                    | BuiltinOp::ToTrace
                    | BuiltinOp::CounterExample
                    | BuiltinOp::PickSuccessor
                    | BuiltinOp::TLCCache
                    | BuiltinOp::ToJson
                    | BuiltinOp::ToJsonArray
                    | BuiltinOp::ToJsonObject
                    | BuiltinOp::JsonSerialize
                    | BuiltinOp::JsonDeserialize
                    | BuiltinOp::NdJsonSerialize
                    | BuiltinOp::NdJsonDeserialize
                    | BuiltinOp::ToCBOR
                    | BuiltinOp::FromCBOR
                    | BuiltinOp::CBORSerialize
                    | BuiltinOp::CBORDeserialize
                    | BuiltinOp::IOSerialize
                    | BuiltinOp::IODeserialize
                    | BuiltinOp::Serialize
                    | BuiltinOp::Deserialize
                    | BuiltinOp::IOExec
                    | BuiltinOp::IOEnvExec
                    | BuiltinOp::IOExecTemplate
                    | BuiltinOp::IOEnvExecTemplate
                    | BuiltinOp::IOEnv
                    | BuiltinOp::Atoi
                    | BuiltinOp::CSVWrite
                    | BuiltinOp::CSVWriteRecord
                    | BuiltinOp::CSVRead
                    | BuiltinOp::CSVRecords
                    | BuiltinOp::SVGElemToString
                    | BuiltinOp::NodeOfRingNetwork
                    | BuiltinOp::NodesOfDirectedMultiGraph
                    | BuiltinOp::PointOnLine
                    | BuiltinOp::DotDiGraph
                    | BuiltinOp::ChiSquare,
                ..
            }
    );
    if !bad {
        visit_expr_children(expr, &mut |c| {
            if !bad && expr_can_div_mod_or_side_fx(c) {
                bad = true;
            }
        });
    }
    bad
}

const fn is_scalar_literal(expr: &HirExpr) -> bool {
    matches!(expr, HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_))
}

const fn scalar_literal_kind(expr: &HirExpr) -> Option<u8> {
    match expr {
        HirExpr::Int(_) => Some(DOM_STUTTER_REQ_INT),
        HirExpr::Bool(_) => Some(DOM_STUTTER_REQ_BOOL),
        HirExpr::Str(_) => Some(DOM_STUTTER_REQ_STR),
        _ => None,
    }
}

/// Returns `true` if `expr` may fail at runtime or perform side effects.
///
/// Only strictly total, side-effect-free leaf/structural expressions (and `dom_f[dom_x]`
/// when `in_dom = Some((dom_f, dom_x))`, or `dom_f` itself as a `StateVar`) return `false`;
/// everything else returns `true` so optimizations like filter fusion and lazy argument
/// unboxing never reorder errors or side effects relative to TLC or freeze a state var before priming.
#[must_use]
pub fn expr_can_fail_or_side_fx(expr: &HirExpr, in_dom: Option<(&HirExpr, LocalId)>) -> bool {
    match expr {
        HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) | HirExpr::LocalVar { .. } => false,
        HirExpr::StateVar { .. } => {
            in_dom.is_none_or(|(dom_f, _)| !hir_structurally_eq(expr, dom_f))
        }
        HirExpr::Tuple(items, _) => items.iter().any(|it| expr_can_fail_or_side_fx(it, in_dom)),
        HirExpr::SetEnum(items, _) => items.iter().any(|it| !is_scalar_literal(it)),
        HirExpr::RecordCtor(fields, _) => fields
            .iter()
            .any(|(_, e)| expr_can_fail_or_side_fx(e, in_dom)),
        HirExpr::BinOp {
            op: BinOp::Eq | BinOp::Neq,
            lhs,
            rhs,
            ..
        } => !matches!(
            (scalar_literal_kind(lhs), scalar_literal_kind(rhs)),
            (Some(a), Some(b)) if a == b
        ),
        HirExpr::FuncApp { func, args, .. } => {
            if args.len() == 1
                && let Some((dom_f, dom_x)) = in_dom
            {
                !(hir_structurally_eq(func, dom_f) && is_local_var(&args[0], dom_x))
            } else {
                true
            }
        }
        _ => true,
    }
}

/// Returns `true` if evaluating `set` (without error) guarantees every yielded element
/// is a scalar literal (`Bool`, `Int`, or `Str`).
#[must_use]
pub fn set_elements_are_finite_scalars(set: &HirExpr) -> bool {
    match set {
        HirExpr::SetEnum(items, _) => items.iter().all(is_scalar_literal),
        HirExpr::BinOp {
            op: BinOp::Range, ..
        } => true,
        _ => false,
    }
}

/// Returns `true` iff `expr` is a strictly total, side-effect-free boolean expression
/// (given `in_dom = Some((dom_f, dom_x))` where `dom_f[dom_x]` is guaranteed in-domain,
/// and `scalar_local` optionally naming a binder variable guaranteed to hold a scalar value).
#[must_use]
pub fn expr_is_total_bool_with_scalar(
    expr: &HirExpr,
    in_dom: Option<(&HirExpr, LocalId)>,
    scalar_local: Option<LocalId>,
) -> bool {
    match expr {
        HirExpr::Bool(_) => true,
        HirExpr::Not(inner, _) => expr_is_total_bool_with_scalar(inner, in_dom, scalar_local),
        HirExpr::BinOp {
            op: BinOp::Eq | BinOp::Neq,
            lhs,
            rhs,
            ..
        } => {
            let is_total_eq_term = |e: &HirExpr| {
                is_scalar_literal(e)
                    || matches!(
                        e,
                        HirExpr::LocalVar { local, .. }
                            if in_dom.is_some_and(|(_, x)| *local == x)
                                || scalar_local.is_some_and(|x| *local == x)
                    )
            };
            is_total_eq_term(lhs) && is_total_eq_term(rhs)
        }
        HirExpr::And(items, _) | HirExpr::Or(items, _) => items
            .iter()
            .all(|it| expr_is_total_bool_with_scalar(it, in_dom, scalar_local)),
        _ => false,
    }
}

/// Returns `true` iff `expr` is a strictly total, side-effect-free boolean expression
/// (given `in_dom = Some((dom_f, dom_x))` where `dom_f[dom_x]` is guaranteed in-domain).
#[must_use]
pub fn expr_is_total_bool(expr: &HirExpr, in_dom: Option<(&HirExpr, LocalId)>) -> bool {
    expr_is_total_bool_with_scalar(expr, in_dom, None)
}

/// Detects `[x \in {y \in DOMAIN f : pred(y)} |-> body(x)]`.
#[must_use]
pub fn try_filtered_domain_func_ctor(expr: &HirExpr) -> Option<FilteredDomainFuncCtor<'_>> {
    let HirExpr::FuncCtor { binders, body, .. } = expr else {
        return None;
    };
    if binders.len() != 1 {
        return None;
    }
    let BinderPattern::Single(x_local) = binders[0].pattern else {
        return None;
    };
    let HirExpr::SetFilter { binder, pred, .. } = binders[0].set.as_ref() else {
        return None;
    };
    if expr_can_div_mod_or_side_fx(pred) || expr_has_direct_side_effect_opt(body) {
        return None;
    }
    let BinderPattern::Single(y_local) = binder.pattern else {
        return None;
    };
    let HirExpr::Domain(func, _) = binder.set.as_ref() else {
        return None;
    };
    if expr_uses_local(func, y_local)
        || expr_uses_local(func, x_local)
        || (!expr_is_total_bool(pred, Some((func, y_local)))
            && expr_can_fail_or_side_fx(body, Some((func, x_local))))
    {
        return None;
    }
    Some(FilteredDomainFuncCtor {
        x_local,
        y_local,
        func,
        pred,
        body,
    })
}

/// Detects `[x \in DOMAIN f |-> body(x)]`.
#[must_use]
pub fn try_domain_func_ctor(expr: &HirExpr) -> Option<DomainFuncCtor<'_>> {
    let HirExpr::FuncCtor { binders, body, .. } = expr else {
        return None;
    };
    if binders.len() != 1 {
        return None;
    }
    let BinderPattern::Single(x_local) = binders[0].pattern else {
        return None;
    };
    let HirExpr::Domain(func, _) = binders[0].set.as_ref() else {
        return None;
    };
    if expr_uses_local(func, x_local) {
        return None;
    }
    Some(DomainFuncCtor {
        x_local,
        func,
        body,
    })
}

fn expr_mentions_local(expr: &HirExpr, target: LocalId) -> bool {
    let mut found = match expr {
        HirExpr::LocalVar { local, .. } | HirExpr::LocalCall { local, .. } => *local == target,
        _ => false,
    };
    if !found {
        visit_expr_children(expr, &mut |c| {
            if !found && expr_mentions_local(c, target) {
                found = true;
            }
        });
    }
    found
}

fn hir_structurally_eq(a: &HirExpr, b: &HirExpr) -> bool {
    hir_alpha_eq(a, LocalId(u16::MAX), b, LocalId(u16::MAX))
}

#[allow(clippy::too_many_lines)]
fn hir_alpha_eq(a: &HirExpr, la: LocalId, b: &HirExpr, lb: LocalId) -> bool {
    match (a, b) {
        (HirExpr::Bool(x), HirExpr::Bool(y)) => x == y,
        (HirExpr::Int(x), HirExpr::Int(y)) => x == y,
        (HirExpr::Str(x), HirExpr::Str(y)) => x == y,
        (HirExpr::BuiltinSet(x), HirExpr::BuiltinSet(y)) => x == y,
        (HirExpr::StateVar { var: x, .. }, HirExpr::StateVar { var: y, .. }) => x == y,
        (HirExpr::LocalVar { local: x, .. }, HirExpr::LocalVar { local: y, .. }) => {
            if *x == la {
                *y == lb
            } else {
                *x == *y && *y != lb
            }
        }
        (HirExpr::Const { cid: x, op: ox, .. }, HirExpr::Const { cid: y, op: oy, .. }) => {
            x == y && ox == oy
        }
        (
            HirExpr::OpCall {
                op: ox, args: ax, ..
            },
            HirExpr::OpCall {
                op: oy, args: ay, ..
            },
        ) => ox == oy && slice_alpha_eq(ax, la, ay, lb),
        (
            HirExpr::FieldAccess {
                record: rx,
                field: fx,
                ..
            },
            HirExpr::FieldAccess {
                record: ry,
                field: fy,
                ..
            },
        ) => fx == fy && hir_alpha_eq(rx, la, ry, lb),
        (
            HirExpr::FuncApp {
                func: fx, args: ax, ..
            },
            HirExpr::FuncApp {
                func: fy, args: ay, ..
            },
        ) => hir_alpha_eq(fx, la, fy, lb) && slice_alpha_eq(ax, la, ay, lb),
        (HirExpr::Domain(x, _), HirExpr::Domain(y, _))
        | (HirExpr::Not(x, _), HirExpr::Not(y, _))
        | (HirExpr::Subset(x, _), HirExpr::Subset(y, _))
        | (HirExpr::BigUnion(x, _), HirExpr::BigUnion(y, _))
        | (HirExpr::Prime(x, _), HirExpr::Prime(y, _)) => hir_alpha_eq(x, la, y, lb),
        (
            HirExpr::UnaryOp {
                op: ox, expr: x, ..
            },
            HirExpr::UnaryOp {
                op: oy, expr: y, ..
            },
        ) => ox == oy && hir_alpha_eq(x, la, y, lb),
        (
            HirExpr::BinOp {
                op: ox,
                lhs: lx,
                rhs: rx,
                ..
            },
            HirExpr::BinOp {
                op: oy,
                lhs: ly,
                rhs: ry,
                ..
            },
        ) => ox == oy && hir_alpha_eq(lx, la, ly, lb) && hir_alpha_eq(rx, la, ry, lb),
        (HirExpr::Implies(lx, rx, _), HirExpr::Implies(ly, ry, _))
        | (HirExpr::Iff(lx, rx, _), HirExpr::Iff(ly, ry, _)) => {
            hir_alpha_eq(lx, la, ly, lb) && hir_alpha_eq(rx, la, ry, lb)
        }
        (HirExpr::And(ax, _), HirExpr::And(ay, _))
        | (HirExpr::Or(ax, _), HirExpr::Or(ay, _))
        | (HirExpr::SetEnum(ax, _), HirExpr::SetEnum(ay, _))
        | (HirExpr::Tuple(ax, _), HirExpr::Tuple(ay, _)) => slice_alpha_eq(ax, la, ay, lb),
        (
            HirExpr::Builtin {
                op: ox, args: ax, ..
            },
            HirExpr::Builtin {
                op: oy, args: ay, ..
            },
        ) => ox == oy && slice_alpha_eq(ax, la, ay, lb),
        (
            HirExpr::If {
                cond: cx,
                then_br: tx,
                else_br: ex,
                ..
            },
            HirExpr::If {
                cond: cy,
                then_br: ty,
                else_br: ey,
                ..
            },
        ) => {
            hir_alpha_eq(cx, la, cy, lb)
                && hir_alpha_eq(tx, la, ty, lb)
                && hir_alpha_eq(ex, la, ey, lb)
        }
        (HirExpr::RecordCtor(fx, _), HirExpr::RecordCtor(fy, _)) => {
            fx.len() == fy.len()
                && fx
                    .iter()
                    .zip(fy.iter())
                    .all(|((sx, vx), (sy, vy))| sx == sy && hir_alpha_eq(vx, la, vy, lb))
        }
        _ => false,
    }
}

fn slice_alpha_eq(ax: &[HirExpr], la: LocalId, ay: &[HirExpr], lb: LocalId) -> bool {
    ax.len() == ay.len()
        && ax
            .iter()
            .zip(ay.iter())
            .all(|(x, y)| hir_alpha_eq(x, la, y, lb))
}

fn compute_op_can_recurse(spec: &CompiledSpec, calls_self: &[bool]) -> Vec<bool> {
    let n = spec.ops.len();
    let mut adj = vec![Vec::new(); n];
    let mut has_local_call = vec![false; n];
    for (idx, op) in spec.ops.iter().enumerate() {
        if let OpBody::Expr(expr) = &op.body {
            collect_op_calls_and_local_calls(expr, &mut adj[idx], &mut has_local_call[idx]);
        }
    }
    let mut out = vec![false; n];
    for idx in 0..n {
        if spec.ops[idx].is_recursive
            || calls_self[idx]
            || spec.ops[idx].params.iter().any(|p| p.arity > 0)
            || has_local_call[idx]
            || can_reach_target(&adj, idx)
        {
            out[idx] = true;
        }
    }
    out
}

fn collect_op_calls_and_local_calls(
    expr: &HirExpr,
    calls: &mut Vec<usize>,
    has_local_call: &mut bool,
) {
    match expr {
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } => {
            calls.push(usize::from(op.0));
        }
        HirExpr::LocalCall { .. } => {
            *has_local_call = true;
        }
        _ => {}
    }
    visit_expr_children(expr, &mut |child| {
        collect_op_calls_and_local_calls(child, calls, has_local_call);
    });
}

fn can_reach_target(adj: &[Vec<usize>], start: usize) -> bool {
    let mut seen = vec![false; adj.len()];
    let mut stack: Vec<usize> = adj[start].clone();
    while let Some(u) = stack.pop() {
        if u == start {
            return true;
        }
        if u < adj.len() && !seen[u] {
            seen[u] = true;
            stack.extend_from_slice(&adj[u]);
        }
    }
    false
}

fn analyze_param0_field_projection(
    spec: &CompiledSpec,
    target: LocalId,
    expr: &HirExpr,
) -> Option<(Vec<StrId>, Vec<OpId>)> {
    let mut fields = Vec::new();
    let mut guard_ops = Vec::new();
    let mut visited = HashSet::new();
    if !collect_param_field_uses(
        spec,
        expr,
        target,
        &mut fields,
        &mut guard_ops,
        &mut visited,
    ) || fields.is_empty()
    {
        return None;
    }
    fields.sort_unstable();
    fields.dedup();
    if fields.len() > 2 {
        return None;
    }
    guard_ops.sort_unstable_by_key(|id| id.0);
    guard_ops.dedup();
    Some((fields, guard_ops))
}

#[allow(clippy::too_many_lines)]
fn collect_param_field_uses(
    spec: &CompiledSpec,
    expr: &HirExpr,
    target: LocalId,
    fields: &mut Vec<StrId>,
    guard_ops: &mut Vec<OpId>,
    visited: &mut HashSet<(OpId, usize)>,
) -> bool {
    match expr {
        HirExpr::LocalVar { local, .. } => *local != target,
        HirExpr::Lambda { params, body, .. } => {
            params.contains(&target)
                || collect_param_field_uses(spec, body, target, fields, guard_ops, visited)
        }
        HirExpr::LocalCall { .. } | HirExpr::OpRef { .. } => !expr_uses_local(expr, target),
        HirExpr::FieldAccess { record, field, .. } => {
            if let HirExpr::LocalVar { local, .. } = record.as_ref()
                && *local == target
            {
                fields.push(*field);
                true
            } else {
                collect_param_field_uses(spec, record, target, fields, guard_ops, visited)
            }
        }
        HirExpr::OpCall { op, args, .. } => {
            let def = spec.op(*op);
            let can_inline = def.params.len() == args.len()
                && def.params.iter().all(|p| p.arity == 0)
                && def.level <= OpLevel::State
                && matches!(&def.body, OpBody::Expr(_));
            for (k, arg) in args.iter().enumerate() {
                if let HirExpr::LocalVar { local, .. } = arg
                    && *local == target
                {
                    if !can_inline {
                        return false;
                    }
                    guard_ops.push(*op);
                    if visited.insert((*op, k))
                        && let OpBody::Expr(callee_body) = &def.body
                        && !collect_param_field_uses(
                            spec,
                            callee_body,
                            def.params[k].local,
                            fields,
                            guard_ops,
                            visited,
                        )
                    {
                        return false;
                    }
                } else if !collect_param_field_uses(spec, arg, target, fields, guard_ops, visited) {
                    return false;
                }
            }
            true
        }
        HirExpr::Let { defs, body, .. } => {
            let mut shadowed = false;
            for d in defs {
                if !shadowed
                    && !d.params.iter().any(|p| p.local == target)
                    && !collect_param_field_uses(spec, &d.body, target, fields, guard_ops, visited)
                {
                    return false;
                }
                if d.local == target {
                    shadowed = true;
                }
            }
            shadowed || collect_param_field_uses(spec, body, target, fields, guard_ops, visited)
        }
        HirExpr::Forall { binders, body, .. }
        | HirExpr::Exists { binders, body, .. }
        | HirExpr::SetMap {
            binders,
            expr: body,
            ..
        }
        | HirExpr::FuncCtor { binders, body, .. } => {
            for b in binders {
                if !collect_param_field_uses(spec, &b.set, target, fields, guard_ops, visited) {
                    return false;
                }
                if pattern_binds_local(&b.pattern, target) {
                    return true;
                }
            }
            collect_param_field_uses(spec, body, target, fields, guard_ops, visited)
        }
        HirExpr::RecFunc {
            self_local,
            binders,
            body,
            ..
        } => {
            for b in binders {
                if !collect_param_field_uses(spec, &b.set, target, fields, guard_ops, visited) {
                    return false;
                }
                if pattern_binds_local(&b.pattern, target) {
                    return true;
                }
            }
            if *self_local == target {
                return true;
            }
            collect_param_field_uses(spec, body, target, fields, guard_ops, visited)
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            if !collect_param_field_uses(spec, &binder.set, target, fields, guard_ops, visited) {
                return false;
            }
            if pattern_binds_local(&binder.pattern, target) {
                return true;
            }
            collect_param_field_uses(spec, body, target, fields, guard_ops, visited)
        }
        HirExpr::Except { base, updates, .. } => {
            if !collect_param_field_uses(spec, base, target, fields, guard_ops, visited) {
                return false;
            }
            for u in updates {
                for step in &u.path {
                    if let ExceptStep::Index(es) = step
                        && !es.iter().all(|e| {
                            collect_param_field_uses(spec, e, target, fields, guard_ops, visited)
                        })
                    {
                        return false;
                    }
                }
                if u.at_local != target
                    && !collect_param_field_uses(spec, &u.value, target, fields, guard_ops, visited)
                {
                    return false;
                }
            }
            true
        }
        _ => {
            let mut ok = true;
            visit_expr_children(expr, &mut |child| {
                if ok && !collect_param_field_uses(spec, child, target, fields, guard_ops, visited)
                {
                    ok = false;
                }
            });
            ok
        }
    }
}

fn is_safe_param_indep_hoist(spec: &CompiledSpec, expr: &HirExpr) -> bool {
    let mut visited = HashSet::new();
    is_safe_param_indep_hoist_rec(spec, expr, &mut visited)
}

fn is_safe_param_indep_hoist_rec(
    spec: &CompiledSpec,
    expr: &HirExpr,
    visited: &mut HashSet<OpId>,
) -> bool {
    if matches!(
        expr,
        HirExpr::Prime(_, _)
            | HirExpr::Unchanged(_, _)
            | HirExpr::Enabled(_, _)
            | HirExpr::EnabledScope { .. }
            | HirExpr::LocalCall { .. }
            | HirExpr::Lambda { .. }
            | HirExpr::OpRef { .. }
            | HirExpr::Always(_, _)
            | HirExpr::Eventually(_, _)
            | HirExpr::LeadsTo(_, _, _)
            | HirExpr::WhilePlus(_, _, _)
            | HirExpr::TempForall { .. }
            | HirExpr::TempExists { .. }
            | HirExpr::ActionCompose(_, _, _)
            | HirExpr::Real(_, _)
            | HirExpr::Unbounded(_)
            | HirExpr::BoxAction { .. }
            | HirExpr::AngleAction { .. }
            | HirExpr::WeakFairness { .. }
            | HirExpr::StrongFairness { .. }
            | HirExpr::Builtin {
                op: BuiltinOp::Print
                    | BuiltinOp::PrintT
                    | BuiltinOp::Assert
                    | BuiltinOp::AssertEq
                    | BuiltinOp::AssertError
                    | BuiltinOp::TLCModelValue
                    | BuiltinOp::RandomElement
                    | BuiltinOp::RandomSubset
                    | BuiltinOp::RandomSetOfSubsets
                    | BuiltinOp::TestRandomSetOfSubsets
                    | BuiltinOp::JavaTime
                    | BuiltinOp::TLCEval
                    | BuiltinOp::TLCDefer
                    | BuiltinOp::ToolboxTETrace
                    | BuiltinOp::ToolboxTEPosition
                    | BuiltinOp::TLCGet
                    | BuiltinOp::TLCSet
                    | BuiltinOp::TLCGetOrDefault
                    | BuiltinOp::Trace
                    | BuiltinOp::CounterExample
                    | BuiltinOp::PickSuccessor
                    | BuiltinOp::TLCCache
                    | BuiltinOp::JsonSerialize
                    | BuiltinOp::JsonDeserialize
                    | BuiltinOp::NdJsonSerialize
                    | BuiltinOp::NdJsonDeserialize
                    | BuiltinOp::CBORSerialize
                    | BuiltinOp::CBORDeserialize
                    | BuiltinOp::FromCBOR
                    | BuiltinOp::DotDiGraph
                    | BuiltinOp::IOSerialize
                    | BuiltinOp::IODeserialize
                    | BuiltinOp::Serialize
                    | BuiltinOp::Deserialize
                    | BuiltinOp::IOExec
                    | BuiltinOp::IOEnvExec
                    | BuiltinOp::IOExecTemplate
                    | BuiltinOp::IOEnvExecTemplate
                    | BuiltinOp::IOEnv
                    | BuiltinOp::CSVWrite
                    | BuiltinOp::CSVWriteRecord
                    | BuiltinOp::CSVRead
                    | BuiltinOp::CSVRecords,
                ..
            }
    ) {
        return false;
    }
    if let HirExpr::OpCall { op, .. } = expr {
        let def = spec.op(*op);
        if def.level > OpLevel::State {
            return false;
        }
        if visited.insert(*op)
            && let OpBody::Expr(body) = &def.body
            && !is_safe_param_indep_hoist_rec(spec, body, visited)
        {
            return false;
        }
    }
    let mut ok = true;
    visit_expr_children(expr, &mut |child| {
        if ok && !is_safe_param_indep_hoist_rec(spec, child, visited) {
            ok = false;
        }
    });
    ok
}

/// Literal compatibility flag: value can be compared via `=`/`#` against an integer literal.
pub const DOM_STUTTER_REQ_INT: u8 = eistla_ir::STUTTER_REQ_INT;
/// Literal compatibility flag: value can be compared via `=`/`#` against a boolean literal.
pub const DOM_STUTTER_REQ_BOOL: u8 = eistla_ir::STUTTER_REQ_BOOL;
/// Literal compatibility flag: value can be compared via `=`/`#` against a string literal.
pub const DOM_STUTTER_REQ_STR: u8 = eistla_ir::STUTTER_REQ_STR;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DomStutterLit {
    Bool(bool),
    Int(i64),
    Str(StrId),
}

impl DomStutterLit {
    const fn req_mask(self) -> u8 {
        match self {
            Self::Int(_) => DOM_STUTTER_REQ_INT,
            Self::Bool(_) => DOM_STUTTER_REQ_BOOL,
            Self::Str(_) => DOM_STUTTER_REQ_STR,
        }
    }
}

enum DomStutterConj {
    FalseErrorFree(u8),
    BoolErrorFree(u8),
    Unknown,
}

const fn match_dom_stutter_lit(expr: &HirExpr) -> Option<DomStutterLit> {
    match expr {
        HirExpr::Bool(b) => Some(DomStutterLit::Bool(*b)),
        HirExpr::Int(n) => Some(DomStutterLit::Int(*n)),
        HirExpr::Str(s) => Some(DomStutterLit::Str(*s)),
        _ => None,
    }
}

const fn is_var_or_prime_var(expr: &HirExpr, target_var: VarId) -> bool {
    match expr {
        HirExpr::StateVar { var, .. } => var.0 == target_var.0,
        HirExpr::Prime(inner, _) => {
            matches!(&**inner, HirExpr::StateVar { var, .. } if var.0 == target_var.0)
        }
        _ => false,
    }
}

fn is_var_indexed_by_local(expr: &HirExpr, b_local: LocalId, target_var: VarId) -> bool {
    matches!(
        expr,
        HirExpr::FuncApp { func, args, .. }
            if args.len() == 1
                && is_local_var(&args[0], b_local)
                && is_var_or_prime_var(func, target_var)
    )
}

fn eval_dom_stutter_cmp(
    op: BinOp,
    lhs: &HirExpr,
    rhs: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
    eq_lits: &mut Vec<DomStutterLit>,
) -> DomStutterConj {
    let same = is_var_indexed_by_local(lhs, b_local, target_var)
        && is_var_indexed_by_local(rhs, b_local, target_var);
    let lit = if is_var_indexed_by_local(lhs, b_local, target_var) {
        match_dom_stutter_lit(rhs)
    } else if is_var_indexed_by_local(rhs, b_local, target_var) {
        match_dom_stutter_lit(lhs)
    } else {
        None
    };
    match op {
        BinOp::Neq => {
            if same {
                return DomStutterConj::FalseErrorFree(0);
            }
            if let Some(l) = lit {
                let req = l.req_mask();
                return if eq_lits.contains(&l) {
                    DomStutterConj::FalseErrorFree(req)
                } else {
                    DomStutterConj::BoolErrorFree(req)
                };
            }
            DomStutterConj::Unknown
        }
        BinOp::Eq => {
            if same {
                return DomStutterConj::BoolErrorFree(0);
            }
            if let Some(l) = lit {
                let req = l.req_mask();
                if eq_lits.iter().any(|&el| el != l) {
                    return DomStutterConj::FalseErrorFree(req);
                }
                if !eq_lits.contains(&l) {
                    eq_lits.push(l);
                }
                return DomStutterConj::BoolErrorFree(req);
            }
            DomStutterConj::Unknown
        }
        _ => DomStutterConj::Unknown,
    }
}

fn eval_dom_stutter_conj(
    expr: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
    eq_lits: &mut Vec<DomStutterLit>,
) -> DomStutterConj {
    match expr {
        HirExpr::Bool(false) => DomStutterConj::FalseErrorFree(0),
        HirExpr::Bool(true) => DomStutterConj::BoolErrorFree(0),
        HirExpr::Not(inner, _) => {
            if let HirExpr::BinOp {
                op: BinOp::In,
                lhs,
                rhs,
                ..
            } = inner.as_ref()
                && is_local_var(lhs, b_local)
                && let HirExpr::Domain(dom_f, _) = rhs.as_ref()
                && is_var_or_prime_var(dom_f, target_var)
            {
                return DomStutterConj::FalseErrorFree(0);
            }
            DomStutterConj::Unknown
        }
        HirExpr::BinOp {
            op: op @ (BinOp::In | BinOp::NotIn),
            lhs,
            rhs,
            ..
        } if is_local_var(lhs, b_local) => {
            if let HirExpr::Domain(dom_f, _) = rhs.as_ref()
                && is_var_or_prime_var(dom_f, target_var)
            {
                return if *op == BinOp::In {
                    DomStutterConj::BoolErrorFree(0)
                } else {
                    DomStutterConj::FalseErrorFree(0)
                };
            }
            DomStutterConj::Unknown
        }
        HirExpr::BinOp {
            op: op @ (BinOp::Neq | BinOp::Eq),
            lhs,
            rhs,
            ..
        } => eval_dom_stutter_cmp(*op, lhs, rhs, b_local, target_var, eq_lits),
        HirExpr::And(items, _) => {
            let mut req_mask = 0u8;
            let mut all_bool = true;
            for it in items {
                match eval_dom_stutter_conj(it, b_local, target_var, eq_lits) {
                    DomStutterConj::FalseErrorFree(m) => {
                        return DomStutterConj::FalseErrorFree(req_mask | m);
                    }
                    DomStutterConj::BoolErrorFree(m) => {
                        req_mask |= m;
                    }
                    DomStutterConj::Unknown => {
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_bool {
                DomStutterConj::BoolErrorFree(req_mask)
            } else {
                DomStutterConj::Unknown
            }
        }
        HirExpr::Or(items, _) => {
            let mut req_mask = 0u8;
            let mut all_false = true;
            let mut all_bool = true;
            for it in items {
                let mut branch_lits = eq_lits.clone();
                match eval_dom_stutter_conj(it, b_local, target_var, &mut branch_lits) {
                    DomStutterConj::FalseErrorFree(m) => {
                        req_mask |= m;
                    }
                    DomStutterConj::BoolErrorFree(m) => {
                        req_mask |= m;
                        all_false = false;
                    }
                    DomStutterConj::Unknown => {
                        all_false = false;
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_false {
                DomStutterConj::FalseErrorFree(req_mask)
            } else if all_bool {
                DomStutterConj::BoolErrorFree(req_mask)
            } else {
                DomStutterConj::Unknown
            }
        }
        _ => DomStutterConj::Unknown,
    }
}

/// Returns `Some(req_mask)` when the antecedent `lhs` of `\A b \in DOMAIN v' : (lhs => rhs)` is
/// provably error-free `FALSE` whenever `v'` is bitwise-identical to `v`, `b \in DOMAIN v'`,
/// and every range element of `v'` is compatible with `req_mask` (`0` means unconditionally).
#[must_use]
pub fn forall_domain_prime_lhs_false_when_unchanged_guarded(
    lhs: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
) -> Option<u8> {
    let mut eq_lits = Vec::new();
    match eval_dom_stutter_conj(lhs, b_local, target_var, &mut eq_lits) {
        DomStutterConj::FalseErrorFree(req_mask) => Some(req_mask),
        DomStutterConj::BoolErrorFree(_) | DomStutterConj::Unknown => None,
    }
}

/// Returns `true` when the antecedent `lhs` of `\A b \in DOMAIN v' : (lhs => rhs)` is
/// unconditionally error-free `FALSE` whenever `v'` is bitwise-identical to `v` and `b \in DOMAIN v'`.
#[cfg(test)]
#[must_use]
pub fn forall_domain_prime_lhs_false_when_unchanged(
    lhs: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
) -> bool {
    forall_domain_prime_lhs_false_when_unchanged_guarded(lhs, b_local, target_var) == Some(0)
}
