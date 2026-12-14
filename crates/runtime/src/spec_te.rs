//! Valid TLA+ AST rendering for `-generateSpecTE` (`SpecTE.tla`).
//!
//! Renders trace state values—including large or infinite [`LazySet::SetPred`]
//! and [`Value::LazyFunc`] values—as parseable TLA+ expressions without
//! placeholder strings such as `<set filter>` or `[<lazy function over ...>]`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

use eistla_ir::{
    AtomId, BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CompiledSpec, EvalContext,
    ExceptStep, HirExpr, InternTable, LazyFuncEvalWireRepr, LazyFuncWireRepr, LazySet, LocalId,
    LocalOpDef, OpBody, Perm, SetPredWireBinding, SetPredWireCallable, SetPredWireRepr,
    SetPredWireView, Span, UnaryOp, Value,
};

const SPEC_TE_ENUM_LIMIT: u128 = 64;

pub(crate) struct SpecTeRenderCtx<'a> {
    spec: &'a CompiledSpec,
    ctx: &'a dyn EvalContext,
    intern: &'a InternTable,
    pub(crate) uses_integers: bool,
    pub(crate) uses_reals: bool,
    pub(crate) extra_atoms: BTreeSet<String>,
    next_id: usize,
}

impl<'a> SpecTeRenderCtx<'a> {
    pub(crate) fn new(
        spec: &'a CompiledSpec,
        ctx: &'a dyn EvalContext,
        intern: &'a InternTable,
    ) -> Self {
        Self {
            spec,
            ctx,
            intern,
            uses_integers: false,
            uses_reals: false,
            extra_atoms: BTreeSet::new(),
            next_id: 0,
        }
    }

    fn fresh_ident(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("_te_{prefix}{id}")
    }

    fn record_atom(&mut self, aid: AtomId) -> String {
        let name = self.intern.get_atom(aid);
        if !self.spec.constants.iter().any(|c| c.name == name)
            && !self.spec.ops.iter().any(|o| o.name == name)
        {
            self.extra_atoms.insert(name.clone());
        }
        name
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn format_value(&mut self, val: &Value) -> String {
        match val {
            Value::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
            Value::Int(n) => {
                if *n < 0 {
                    self.uses_integers = true;
                }
                n.to_string()
            }
            Value::Real(n, d) => {
                self.uses_reals = true;
                format!("({n} / {d})")
            }
            Value::Infinity(neg) => {
                self.uses_reals = true;
                if *neg {
                    "(-Infinity)".to_owned()
                } else {
                    "Infinity".to_owned()
                }
            }
            Value::Str(sid) => {
                format!("\"{}\"", escape_tla_string(&self.intern.get_str(*sid)))
            }
            Value::Atom(aid) => self.record_atom(*aid),
            Value::AtomSet(mask) => {
                let mut parts = Vec::new();
                let mut bits = *mask;
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    let aid = AtomId(u16::try_from(bit).unwrap_or(0));
                    parts.push(self.record_atom(aid));
                }
                format!("{{{}}}", parts.join(", "))
            }
            Value::IntRange(lo, hi) => {
                if *lo < 0 || *hi < 0 {
                    self.uses_integers = true;
                }
                format!("({lo}..{hi})")
            }
            Value::Set(items) => {
                let parts: Vec<String> = items.iter().map(|v| self.format_value(v)).collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Seq(items) => {
                let parts: Vec<String> = items.iter().map(|v| self.format_value(v)).collect();
                format!("<<{}>>", parts.join(", "))
            }
            Value::Record(fields) => {
                if fields.is_empty() {
                    return "<<>>".to_owned();
                }
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        format!("{} |-> {}", self.intern.get_str(*k), self.format_value(v))
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Value::AtomFunc(entries) => {
                if entries.is_empty() {
                    return "<<>>".to_owned();
                }
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        let k_str = self.record_atom(*k);
                        let v_str = self.format_value(v);
                        format!("({k_str} :> {v_str})")
                    })
                    .collect();
                format!("({})", parts.join(" @@ "))
            }
            Value::Func(entries) => {
                if entries.is_empty() {
                    return "<<>>".to_owned();
                }
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        let k_str = self.format_value(k);
                        let v_str = self.format_value(v);
                        format!("({k_str} :> {v_str})")
                    })
                    .collect();
                format!("({})", parts.join(" @@ "))
            }
            Value::LazySet(lazy) => self.format_lazy_set(val, lazy),
            Value::LazyFunc(lf) => {
                let dom = lf.eval.domain();
                if dom.is_finite()
                    && dom.allows_empty_cross_enum(Span::default())
                    && dom
                        .exact_cardinality_u128(Span::default())
                        .is_ok_and(|c| c <= SPEC_TE_ENUM_LIMIT)
                    && let Ok(canon) = val.to_canonical_func(Span::default())
                    && !matches!(canon, Value::LazyFunc(_))
                {
                    return self.format_value(&canon);
                }
                if let Some(wire) = lf.to_wire_repr() {
                    return self.format_lazy_func_wire(&wire);
                }
                // Fallback if a custom LazyFuncEval lacks wire repr: try canonicalization anyway.
                if let Ok(canon) = val.to_canonical_func(Span::default())
                    && !matches!(canon, Value::LazyFunc(_))
                {
                    return self.format_value(&canon);
                }
                let k = self.fresh_ident("k");
                let dom_str = self.format_value(dom);
                format!("[{k} \\in {dom_str} |-> TRUE]")
            }
        }
    }

    fn format_lazy_set(&mut self, whole: &Value, lazy: &LazySet) -> String {
        if let LazySet::Unnorm { items, .. } = lazy {
            let parts: Vec<String> = items.iter().map(|v| self.format_value(v)).collect();
            return format!("{{{}}}", parts.join(", "));
        }
        if lazy.is_finite()
            && whole.allows_empty_cross_enum(Span::default())
            && whole
                .exact_cardinality_u128(Span::default())
                .is_ok_and(|n| n <= SPEC_TE_ENUM_LIMIT)
            && let Ok(canon) = whole.to_canonical_with_span(Span::default())
            && !matches!(canon, Value::LazySet(_))
        {
            return self.format_value(&canon);
        }
        match lazy {
            LazySet::Builtin(BuiltinSet::Nat) => "Nat".to_owned(),
            LazySet::Builtin(BuiltinSet::Int) => {
                self.uses_integers = true;
                "Int".to_owned()
            }
            LazySet::Builtin(BuiltinSet::Str) => "STRING".to_owned(),
            LazySet::Builtin(BuiltinSet::Real) => {
                self.uses_reals = true;
                "Real".to_owned()
            }
            LazySet::Builtin(BuiltinSet::Any) => "Any".to_owned(),
            LazySet::Seq(s) => format!("Seq({})", self.format_value(s)),
            LazySet::Subset(base) => format!("(SUBSET {})", self.format_value(base)),
            LazySet::FuncSet { domain, codomain } => {
                format!(
                    "[{} -> {}]",
                    self.format_value(domain),
                    self.format_value(codomain)
                )
            }
            LazySet::RecordSet(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{} : {}", self.intern.get_str(*k), self.format_value(v)))
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            LazySet::Cross(parts) => {
                let rendered: Vec<String> = parts.iter().map(|p| self.format_value(p)).collect();
                format!("({})", rendered.join(" \\X "))
            }
            LazySet::Union(parts) => {
                if parts.is_empty() {
                    return "{}".to_owned();
                }
                let rendered: Vec<String> = parts.iter().map(|p| self.format_value(p)).collect();
                format!("({})", rendered.join(" \\cup "))
            }
            LazySet::Intersect(parts) => {
                if parts.is_empty() {
                    return "{}".to_owned();
                }
                let rendered: Vec<String> = parts.iter().map(|p| self.format_value(p)).collect();
                format!("({})", rendered.join(" \\cap "))
            }
            LazySet::Diff(lhs, rhs) => {
                format!("({} \\ {})", self.format_value(lhs), self.format_value(rhs))
            }
            LazySet::SetPred { base, pred } => {
                if let Some(repr) = pred.to_wire_repr() {
                    return self.format_set_pred_wire(base, &repr);
                }
                let x = self.fresh_ident("x");
                format!("{{ {x} \\in {} : TRUE }}", self.format_value(base))
            }
            LazySet::Unnorm { items, .. } => {
                let parts: Vec<String> = items.iter().map(|v| self.format_value(v)).collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    fn format_set_pred_wire(&mut self, base: &Value, repr: &SetPredWireRepr) -> String {
        let base_str = self.format_value(base);
        let perm = perm_from_atom_pairs(&repr.atom_perm);
        let mut locals = HashMap::new();
        let let_defs = self.render_captured_locals(
            &repr.captured_locals,
            &repr.view,
            repr.in_prime,
            perm.as_ref(),
            &mut locals,
        );
        let pat_str = self.bind_pattern(&repr.pattern, &mut locals);
        let pred_str = self.render_expr(
            &repr.pred,
            &repr.view,
            repr.in_prime,
            perm.as_ref(),
            &locals,
        );
        let core = format!("{{ {pat_str} \\in {base_str} : {pred_str} }}");
        wrap_let_defs(&let_defs, &core)
    }

    fn format_lazy_func_wire(&mut self, wire: &LazyFuncWireRepr) -> String {
        let base_str = match &wire.eval {
            LazyFuncEvalWireRepr::Const { domain, val } => {
                let k = self.fresh_ident("k");
                let dom_str = self.format_value(domain);
                let val_str = self.format_value(val);
                format!("[{k} \\in {dom_str} |-> {val_str}]")
            }
            LazyFuncEvalWireRepr::Lambda { entries, .. } => {
                if entries.is_empty() {
                    "<<>>".to_owned()
                } else {
                    let parts: Vec<String> = entries
                        .iter()
                        .map(|(k, v)| {
                            format!("({} :> {})", self.format_value(k), self.format_value(v))
                        })
                        .collect();
                    format!("({})", parts.join(" @@ "))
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
                atom_perm,
                ..
            } => {
                let perm = perm_from_atom_pairs(atom_perm);
                let mut locals = HashMap::new();
                let mut let_defs = self.render_captured_locals(
                    captured_locals,
                    view,
                    *in_prime,
                    perm.as_ref(),
                    &mut locals,
                );
                let self_name = self_local.map(|sl| {
                    let name = self.fresh_ident("self");
                    locals.insert(sl, name.clone());
                    name
                });
                let binder_str = self.render_runtime_func_binders(binders, domain, &mut locals);
                let body_str = self.render_expr(body, view, *in_prime, perm.as_ref(), &locals);
                if let Some(sn) = self_name {
                    let_defs.push(format!("{sn}[{binder_str}] == {body_str}"));
                    wrap_let_defs(&let_defs, &sn)
                } else {
                    let core = format!("[{binder_str} |-> {body_str}]");
                    wrap_let_defs(&let_defs, &core)
                }
            }
        };

        if wire.overrides.is_empty() {
            return base_str;
        }
        let multi_arity = match &wire.eval {
            LazyFuncEvalWireRepr::Runtime { binders, .. } if binders.len() > 1 => {
                Some(binders.len())
            }
            _ => None,
        };
        let clauses: Vec<String> = wire
            .overrides
            .iter()
            .map(|(k, v)| {
                let key_str = if let Some(arity) = multi_arity
                    && let Value::Seq(items) = k
                    && items.len() == arity
                {
                    items
                        .iter()
                        .map(|it| self.format_value(it))
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    self.format_value(k)
                };
                format!("![{key_str}] = {}", self.format_value(v))
            })
            .collect();
        format!("[{base_str} EXCEPT {}]", clauses.join(", "))
    }

    fn render_runtime_func_binders(
        &mut self,
        binders: &[Binder],
        domain: &Value,
        locals: &mut HashMap<LocalId, String>,
    ) -> String {
        if binders.is_empty() {
            let k = self.fresh_ident("k");
            return format!("{k} \\in {}", self.format_value(domain));
        }
        if binders.len() == 1 {
            let pat = self.bind_pattern(&binders[0].pattern, locals);
            let dom_str = self.format_value(domain);
            return format!("{pat} \\in {dom_str}");
        }
        if let Value::LazySet(ls) = domain
            && let LazySet::Cross(parts) = ls.as_ref()
            && parts.len() == binders.len()
        {
            let mut out = Vec::with_capacity(binders.len());
            for (b, part) in binders.iter().zip(parts.iter()) {
                let pat = self.bind_pattern(&b.pattern, locals);
                let part_str = self.format_value(part);
                out.push(format!("{pat} \\in {part_str}"));
            }
            return out.join(", ");
        }
        let mut pats = Vec::with_capacity(binders.len());
        for b in binders {
            pats.push(self.bind_pattern(&b.pattern, locals));
        }
        let dom_str = self.format_value(domain);
        format!("<<{}>> \\in {dom_str}", pats.join(", "))
    }

    fn bind_pattern(
        &mut self,
        pat: &BinderPattern,
        locals: &mut HashMap<LocalId, String>,
    ) -> String {
        match pat {
            BinderPattern::Single(lid) => {
                let name = self.fresh_ident("v");
                locals.insert(*lid, name.clone());
                name
            }
            BinderPattern::Tuple(lids) => {
                let names: Vec<String> = lids
                    .iter()
                    .map(|lid| {
                        let name = self.fresh_ident("v");
                        locals.insert(*lid, name.clone());
                        name
                    })
                    .collect();
                format!("<<{}>>", names.join(", "))
            }
            BinderPattern::NestedTuple(pats) => {
                let names: Vec<String> =
                    pats.iter().map(|p| self.bind_pattern(p, locals)).collect();
                format!("<<{}>>", names.join(", "))
            }
        }
    }

    fn render_captured_locals(
        &mut self,
        captured: &[(LocalId, SetPredWireBinding)],
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &mut HashMap<LocalId, String>,
    ) -> Vec<String> {
        let mut defs = Vec::new();
        for (lid, binding) in captured {
            let name = self.fresh_ident("c");
            locals.insert(*lid, name.clone());
            match binding {
                SetPredWireBinding::Val(v) => {
                    let val_str = self.format_value(v);
                    defs.push(format!("{name} == {val_str}"));
                }
                SetPredWireBinding::Call(callable) => {
                    self.render_wire_callable(
                        &name, callable, view, in_prime, perm, locals, &mut defs,
                    );
                }
                SetPredWireBinding::Lazy {
                    expr,
                    captured: inner_caps,
                    siblings,
                    in_prime: lazy_prime,
                    cached,
                    ..
                } => {
                    if let Some(val) = cached {
                        let val_str = self.format_value(val);
                        defs.push(format!("{name} == {val_str}"));
                    } else {
                        let mut inner_locals = locals.clone();
                        let mut inner_defs = self.render_captured_locals(
                            inner_caps,
                            view,
                            *lazy_prime,
                            perm,
                            &mut inner_locals,
                        );
                        inner_defs.extend(self.render_local_op_defs(
                            siblings,
                            view,
                            *lazy_prime,
                            perm,
                            &mut inner_locals,
                        ));
                        let body = self.render_expr(expr, view, *lazy_prime, perm, &inner_locals);
                        let wrapped = wrap_let_defs(&inner_defs, &body);
                        defs.push(format!("{name} == {wrapped}"));
                    }
                }
            }
        }
        defs
    }

    #[allow(clippy::too_many_arguments)]
    fn render_wire_callable(
        &mut self,
        name: &str,
        callable: &SetPredWireCallable,
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &HashMap<LocalId, String>,
        defs: &mut Vec<String>,
    ) {
        match callable {
            SetPredWireCallable::OpRef(op) => {
                let op_def = self.spec.op(self.ctx.resolve_op(*op));
                if op_def.params.is_empty() {
                    let body = self.render_op_call(*op, &[], view, in_prime, perm, locals);
                    defs.push(format!("{name} == {body}"));
                } else {
                    let mut inner_locals = locals.clone();
                    let pnames: Vec<String> = op_def
                        .params
                        .iter()
                        .map(|p| {
                            let pn = self.fresh_ident("p");
                            inner_locals.insert(p.local, pn.clone());
                            pn
                        })
                        .collect();
                    let args: Vec<HirExpr> = op_def
                        .params
                        .iter()
                        .map(|p| HirExpr::LocalVar {
                            local: p.local,
                            span: Span::default(),
                        })
                        .collect();
                    let body = self.render_op_call(*op, &args, view, in_prime, perm, &inner_locals);
                    defs.push(format!("{name}({}) == {body}", pnames.join(", ")));
                }
            }
            SetPredWireCallable::Lambda {
                params,
                body,
                captured,
            } => {
                let mut inner_locals = locals.clone();
                let inner_defs =
                    self.render_captured_locals(captured, view, in_prime, perm, &mut inner_locals);
                let pnames: Vec<String> = params
                    .iter()
                    .map(|p| {
                        let pn = self.fresh_ident("p");
                        inner_locals.insert(*p, pn.clone());
                        pn
                    })
                    .collect();
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                let wrapped = wrap_let_defs(&inner_defs, &body_str);
                if pnames.is_empty() {
                    defs.push(format!("{name} == {wrapped}"));
                } else {
                    defs.push(format!("{name}({}) == {wrapped}", pnames.join(", ")));
                }
            }
            SetPredWireCallable::LocalOp {
                def,
                siblings,
                captured,
            } => {
                let mut inner_locals = locals.clone();
                let mut inner_defs =
                    self.render_captured_locals(captured, view, in_prime, perm, &mut inner_locals);
                inner_defs.extend(self.render_local_op_defs(
                    siblings,
                    view,
                    in_prime,
                    perm,
                    &mut inner_locals,
                ));
                let pnames: Vec<String> = def
                    .params
                    .iter()
                    .map(|p| {
                        let pn = self.fresh_ident("p");
                        inner_locals.insert(p.local, pn.clone());
                        pn
                    })
                    .collect();
                let body_str = self.render_expr(&def.body, view, in_prime, perm, &inner_locals);
                let wrapped = wrap_let_defs(&inner_defs, &body_str);
                if pnames.is_empty() {
                    defs.push(format!("{name} == {wrapped}"));
                } else {
                    defs.push(format!("{name}({}) == {wrapped}", pnames.join(", ")));
                }
            }
        }
    }

    fn render_local_op_defs(
        &mut self,
        op_defs: &[LocalOpDef],
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &mut HashMap<LocalId, String>,
    ) -> Vec<String> {
        let mut names = Vec::with_capacity(op_defs.len());
        for d in op_defs {
            let nm = self.fresh_ident("f");
            locals.insert(d.local, nm.clone());
            names.push(nm);
        }
        let mut rendered = Vec::with_capacity(op_defs.len());
        for (d, nm) in op_defs.iter().zip(names) {
            let mut body_locals = locals.clone();
            let pnames: Vec<String> = d
                .params
                .iter()
                .map(|p| {
                    let pn = self.fresh_ident("p");
                    body_locals.insert(p.local, pn.clone());
                    pn
                })
                .collect();
            let body_str = self.render_expr(&d.body, view, in_prime, perm, &body_locals);
            if pnames.is_empty() {
                rendered.push(format!("{nm} == {body_str}"));
            } else {
                rendered.push(format!("{nm}({}) == {body_str}", pnames.join(", ")));
            }
        }
        rendered
    }

    #[allow(clippy::too_many_lines)]
    fn render_expr(
        &mut self,
        expr: &HirExpr,
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &HashMap<LocalId, String>,
    ) -> String {
        match expr {
            HirExpr::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
            HirExpr::Int(n) => {
                if *n < 0 {
                    self.uses_integers = true;
                }
                n.to_string()
            }
            HirExpr::Real(sid, _) => {
                self.uses_reals = true;
                self.intern.get_str(*sid)
            }
            HirExpr::Str(sid) => format!("\"{}\"", escape_tla_string(&self.intern.get_str(*sid))),
            HirExpr::BuiltinSet(bs) => match bs {
                BuiltinSet::Nat => "Nat".to_owned(),
                BuiltinSet::Int => {
                    self.uses_integers = true;
                    "Int".to_owned()
                }
                BuiltinSet::Str => "STRING".to_owned(),
                BuiltinSet::Real => {
                    self.uses_reals = true;
                    "Real".to_owned()
                }
                BuiltinSet::Any => "Any".to_owned(),
            },
            HirExpr::StateVar { var, .. } => {
                if let Some(val) = lookup_view_var(view, var.0, in_prime) {
                    return self.format_value(val);
                }
                self.spec.vars[usize::from(var.0)].name.clone()
            }
            HirExpr::LocalVar { local, .. } => locals
                .get(local)
                .cloned()
                .unwrap_or_else(|| format!("_te_unbound_{}", local.0)),
            HirExpr::Const { cid, op, .. } => {
                if let Some(p) = perm
                    && let Some(val) = self.ctx.const_value(*cid)
                {
                    let permuted = val.permute(p);
                    return self.format_value(&permuted);
                }
                let resolved_op = self.ctx.resolve_op(*op);
                if let Some(val) = self.ctx.const_op_override(resolved_op) {
                    let v = perm.map_or_else(|| val.clone(), |p| val.permute(p));
                    return self.format_value(&v);
                }
                self.spec.constants.get(usize::from(cid.0)).map_or_else(
                    || self.spec.op(resolved_op).name.clone(),
                    |c| c.name.clone(),
                )
            }
            HirExpr::OpRef { op, .. } => {
                let resolved_op = self.ctx.resolve_op(*op);
                let op_def = self.spec.op(resolved_op);
                if op_def.module.0 == 0 && !op_def.name.contains('!') && is_tla_ident(&op_def.name)
                {
                    op_def.name.clone()
                } else {
                    self.render_op_call(*op, &[], view, in_prime, perm, locals)
                }
            }
            HirExpr::OpCall { op, args, .. } => {
                self.render_op_call(*op, args, view, in_prime, perm, locals)
            }
            HirExpr::LocalCall { local, args, .. } => {
                let callee = locals
                    .get(local)
                    .cloned()
                    .unwrap_or_else(|| format!("_te_unbound_{}", local.0));
                if args.is_empty() {
                    callee
                } else {
                    let arg_strs: Vec<String> = args
                        .iter()
                        .map(|a| self.render_expr(a, view, in_prime, perm, locals))
                        .collect();
                    format!("{callee}({})", arg_strs.join(", "))
                }
            }
            HirExpr::Lambda { params, body, .. } => {
                let mut inner_locals = locals.clone();
                let pnames: Vec<String> = params
                    .iter()
                    .map(|p| {
                        let pn = self.fresh_ident("p");
                        inner_locals.insert(*p, pn.clone());
                        pn
                    })
                    .collect();
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("(LAMBDA {} : {body_str})", pnames.join(", "))
            }
            HirExpr::Not(e, _) => {
                format!("(~({}))", self.render_expr(e, view, in_prime, perm, locals))
            }
            HirExpr::And(es, _) => {
                if es.is_empty() {
                    "TRUE".to_owned()
                } else if es.len() == 1 {
                    self.render_expr(&es[0], view, in_prime, perm, locals)
                } else {
                    let parts: Vec<String> = es
                        .iter()
                        .map(|e| format!("({})", self.render_expr(e, view, in_prime, perm, locals)))
                        .collect();
                    format!("({})", parts.join(" /\\ "))
                }
            }
            HirExpr::Or(es, _) => {
                if es.is_empty() {
                    "FALSE".to_owned()
                } else if es.len() == 1 {
                    self.render_expr(&es[0], view, in_prime, perm, locals)
                } else {
                    let parts: Vec<String> = es
                        .iter()
                        .map(|e| format!("({})", self.render_expr(e, view, in_prime, perm, locals)))
                        .collect();
                    format!("({})", parts.join(" \\/ "))
                }
            }
            HirExpr::Implies(a, b, _) => format!(
                "(({}) => ({}))",
                self.render_expr(a, view, in_prime, perm, locals),
                self.render_expr(b, view, in_prime, perm, locals)
            ),
            HirExpr::Iff(a, b, _) => format!(
                "(({}) <=> ({}))",
                self.render_expr(a, view, in_prime, perm, locals),
                self.render_expr(b, view, in_prime, perm, locals)
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => format!(
                "(IF {} THEN {} ELSE {})",
                self.render_expr(cond, view, in_prime, perm, locals),
                self.render_expr(then_br, view, in_prime, perm, locals),
                self.render_expr(else_br, view, in_prime, perm, locals)
            ),
            HirExpr::Case { arms, other, .. } => {
                let mut arm_strs: Vec<String> = arms
                    .iter()
                    .map(|(c, b)| {
                        format!(
                            "{} -> {}",
                            self.render_expr(c, view, in_prime, perm, locals),
                            self.render_expr(b, view, in_prime, perm, locals)
                        )
                    })
                    .collect();
                if let Some(o) = other {
                    arm_strs.push(format!(
                        "OTHER -> {}",
                        self.render_expr(o, view, in_prime, perm, locals)
                    ));
                }
                format!("(CASE {})", arm_strs.join(" [] "))
            }
            HirExpr::Let { defs, body, .. } => {
                let mut inner_locals = locals.clone();
                let let_defs =
                    self.render_local_op_defs(defs, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                wrap_let_defs(&let_defs, &body_str)
            }
            HirExpr::Forall { binders, body, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binders(binders, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("(\\A {b_str} : {body_str})")
            }
            HirExpr::Exists { binders, body, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binders(binders, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("(\\E {b_str} : {body_str})")
            }
            HirExpr::Choose { binder, body, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binder(binder, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("(CHOOSE {b_str} : {body_str})")
            }
            HirExpr::UnaryOp { op, expr, .. } => match op {
                UnaryOp::Neg => {
                    self.uses_integers = true;
                    format!(
                        "(-({}))",
                        self.render_expr(expr, view, in_prime, perm, locals)
                    )
                }
            },
            HirExpr::BinOp { op, lhs, rhs, .. } => {
                let op_str = match op {
                    BinOp::Eq => "=",
                    BinOp::Neq => "/=",
                    BinOp::Lt => "<",
                    BinOp::Le => "<=",
                    BinOp::Gt => ">",
                    BinOp::Ge => ">=",
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::IntDiv => "\\div",
                    BinOp::Mod => "%",
                    BinOp::Pow => "^",
                    BinOp::Range => "..",
                    BinOp::In => "\\in",
                    BinOp::NotIn => "\\notin",
                    BinOp::Subseteq => "\\subseteq",
                    BinOp::Union => "\\cup",
                    BinOp::Intersect => "\\cap",
                    BinOp::SetDiff => "\\",
                    BinOp::Concat => "\\o",
                    BinOp::MapTo => ":>",
                    BinOp::FuncCombine => "@@",
                    BinOp::RealDiv => {
                        self.uses_reals = true;
                        "/"
                    }
                };
                format!(
                    "(({}) {op_str} ({}))",
                    self.render_expr(lhs, view, in_prime, perm, locals),
                    self.render_expr(rhs, view, in_prime, perm, locals)
                )
            }
            HirExpr::SetEnum(items, _) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|e| self.render_expr(e, view, in_prime, perm, locals))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            HirExpr::SetFilter { binder, pred, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binder(binder, view, in_prime, perm, &mut inner_locals);
                let pred_str = self.render_expr(pred, view, in_prime, perm, &inner_locals);
                format!("{{ {b_str} : {pred_str} }}")
            }
            HirExpr::SetMap { expr, binders, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binders(binders, view, in_prime, perm, &mut inner_locals);
                let expr_str = self.render_expr(expr, view, in_prime, perm, &inner_locals);
                format!("{{ {expr_str} : {b_str} }}")
            }
            HirExpr::Subset(s, _) => {
                format!(
                    "(SUBSET ({}))",
                    self.render_expr(s, view, in_prime, perm, locals)
                )
            }
            HirExpr::BigUnion(s, _) => {
                format!(
                    "(UNION ({}))",
                    self.render_expr(s, view, in_prime, perm, locals)
                )
            }
            HirExpr::Cross(parts, _) => {
                let strs: Vec<String> = parts
                    .iter()
                    .map(|e| format!("({})", self.render_expr(e, view, in_prime, perm, locals)))
                    .collect();
                format!("({})", strs.join(" \\X "))
            }
            HirExpr::FuncCtor { binders, body, .. } => {
                let mut inner_locals = locals.clone();
                let b_str = self.render_binders(binders, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("[{b_str} |-> {body_str}]")
            }
            HirExpr::RecFunc {
                self_local,
                binders,
                body,
                ..
            } => {
                let mut inner_locals = locals.clone();
                let self_name = self.fresh_ident("rec");
                inner_locals.insert(*self_local, self_name.clone());
                let b_str = self.render_binders(binders, view, in_prime, perm, &mut inner_locals);
                let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
                format!("(LET {self_name}[{b_str}] == {body_str} IN {self_name})")
            }
            HirExpr::FuncSet {
                domain, codomain, ..
            } => format!(
                "[{} -> {}]",
                self.render_expr(domain, view, in_prime, perm, locals),
                self.render_expr(codomain, view, in_prime, perm, locals)
            ),
            HirExpr::FuncApp { func, args, .. } => {
                let f_str = self.render_expr(func, view, in_prime, perm, locals);
                let arg_strs: Vec<String> = args
                    .iter()
                    .map(|a| self.render_expr(a, view, in_prime, perm, locals))
                    .collect();
                format!("({f_str})[{}]", arg_strs.join(", "))
            }
            HirExpr::Domain(f, _) => {
                format!(
                    "(DOMAIN ({}))",
                    self.render_expr(f, view, in_prime, perm, locals)
                )
            }
            HirExpr::RecordCtor(fields, _) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{} |-> {}",
                            self.intern.get_str(*k),
                            self.render_expr(v, view, in_prime, perm, locals)
                        )
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            HirExpr::RecordSet(fields, _) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{} : {}",
                            self.intern.get_str(*k),
                            self.render_expr(v, view, in_prime, perm, locals)
                        )
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            HirExpr::FieldAccess { record, field, .. } => format!(
                "({}).{}",
                self.render_expr(record, view, in_prime, perm, locals),
                self.intern.get_str(*field)
            ),
            HirExpr::Except { base, updates, .. } => {
                let base_str = self.render_expr(base, view, in_prime, perm, locals);
                let mut upd_strs = Vec::with_capacity(updates.len());
                for u in updates {
                    let mut path_str = String::from("!");
                    for step in &u.path {
                        match step {
                            ExceptStep::Field(f) => {
                                let _ = write!(path_str, ".{}", self.intern.get_str(*f));
                            }
                            ExceptStep::Index(idxs) => {
                                let idx_strs: Vec<String> = idxs
                                    .iter()
                                    .map(|e| self.render_expr(e, view, in_prime, perm, locals))
                                    .collect();
                                let _ = write!(path_str, "[{}]", idx_strs.join(", "));
                            }
                        }
                    }
                    let mut val_locals = locals.clone();
                    val_locals.insert(u.at_local, "@".to_owned());
                    let val_str = self.render_expr(&u.value, view, in_prime, perm, &val_locals);
                    upd_strs.push(format!("{path_str} = {val_str}"));
                }
                format!("[{base_str} EXCEPT {}]", upd_strs.join(", "))
            }
            HirExpr::Tuple(items, _) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|e| self.render_expr(e, view, in_prime, perm, locals))
                    .collect();
                format!("<<{}>>", parts.join(", "))
            }
            HirExpr::Prime(inner, _) => self.render_expr(inner, view, true, perm, locals),
            HirExpr::Unchanged(inner, _) => format!(
                "(UNCHANGED ({}))",
                self.render_expr(inner, view, in_prime, perm, locals)
            ),
            HirExpr::Enabled(inner, _) => format!(
                "(ENABLED ({}))",
                self.render_expr(inner, view, in_prime, perm, locals)
            ),
            HirExpr::Builtin { op, args, .. } => {
                self.render_builtin(*op, args, view, in_prime, perm, locals)
            }
            HirExpr::Always(e, _) => {
                format!(
                    "([] ({}))",
                    self.render_expr(e, view, in_prime, perm, locals)
                )
            }
            HirExpr::Eventually(e, _) => {
                format!(
                    "(<> ({}))",
                    self.render_expr(e, view, in_prime, perm, locals)
                )
            }
            HirExpr::LeadsTo(a, b, _) => format!(
                "(({}) ~> ({}))",
                self.render_expr(a, view, in_prime, perm, locals),
                self.render_expr(b, view, in_prime, perm, locals)
            ),
            HirExpr::BoxAction { action, vars, .. } => format!(
                "([{}]_{})",
                self.render_expr(action, view, in_prime, perm, locals),
                self.render_expr(vars, view, in_prime, perm, locals)
            ),
            HirExpr::AngleAction { action, vars, .. } => format!(
                "(<<{}>>_{})",
                self.render_expr(action, view, in_prime, perm, locals),
                self.render_expr(vars, view, in_prime, perm, locals)
            ),
            HirExpr::WeakFairness { vars, action, .. } => format!(
                "WF_{}({})",
                self.render_expr(vars, view, in_prime, perm, locals),
                self.render_expr(action, view, in_prime, perm, locals)
            ),
            HirExpr::StrongFairness { vars, action, .. } => format!(
                "SF_{}({})",
                self.render_expr(vars, view, in_prime, perm, locals),
                self.render_expr(action, view, in_prime, perm, locals)
            ),
            HirExpr::ActionCompose(a, b, _) => format!(
                "(({}) \\cdot ({}))",
                self.render_expr(a, view, in_prime, perm, locals),
                self.render_expr(b, view, in_prime, perm, locals)
            ),
            HirExpr::WhilePlus(a, b, _) => format!(
                "(({}) -+-> ({}))",
                self.render_expr(a, view, in_prime, perm, locals),
                self.render_expr(b, view, in_prime, perm, locals)
            ),
            HirExpr::TempForall { vars, body, .. } => {
                let mut inner_locals = locals.clone();
                let vnames: Vec<String> = vars
                    .iter()
                    .map(|v| {
                        let vn = self.fresh_ident("tv");
                        inner_locals.insert(*v, vn.clone());
                        vn
                    })
                    .collect();
                format!(
                    "(\\AA {} : {})",
                    vnames.join(", "),
                    self.render_expr(body, view, in_prime, perm, &inner_locals)
                )
            }
            HirExpr::TempExists { vars, body, .. } => {
                let mut inner_locals = locals.clone();
                let vnames: Vec<String> = vars
                    .iter()
                    .map(|v| {
                        let vn = self.fresh_ident("tv");
                        inner_locals.insert(*v, vn.clone());
                        vn
                    })
                    .collect();
                format!(
                    "(\\EE {} : {})",
                    vnames.join(", "),
                    self.render_expr(body, view, in_prime, perm, &inner_locals)
                )
            }
            HirExpr::Unbounded(_) => "Any".to_owned(),
            HirExpr::EnabledVar { unprimed, .. } => {
                self.render_expr(unprimed, view, in_prime, perm, locals)
            }
            HirExpr::EnabledScope { body, .. } => {
                self.render_expr(body, view, in_prime, perm, locals)
            }
        }
    }

    fn render_binders(
        &mut self,
        binders: &[Binder],
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &mut HashMap<LocalId, String>,
    ) -> String {
        let mut parts = Vec::with_capacity(binders.len());
        for b in binders {
            parts.push(self.render_binder(b, view, in_prime, perm, locals));
        }
        parts.join(", ")
    }

    fn render_binder(
        &mut self,
        binder: &Binder,
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &mut HashMap<LocalId, String>,
    ) -> String {
        let set_str = self.render_expr(&binder.set, view, in_prime, perm, locals);
        let pat_str = self.bind_pattern(&binder.pattern, locals);
        format!("{pat_str} \\in {set_str}")
    }

    fn render_op_call(
        &mut self,
        op: eistla_ir::OpId,
        args: &[HirExpr],
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &HashMap<LocalId, String>,
    ) -> String {
        let resolved_op = self.ctx.resolve_op(op);
        if args.is_empty()
            && let Some(val) = self.ctx.const_op_override(resolved_op)
        {
            let v = perm.map_or_else(|| val.clone(), |p| val.permute(p));
            return self.format_value(&v);
        }
        let op_def = self.spec.op(resolved_op);
        if op_def.module.0 == 0 && !op_def.name.contains('!') && is_tla_ident(&op_def.name) {
            if args.is_empty() {
                return op_def.name.clone();
            }
            let arg_strs: Vec<String> = args
                .iter()
                .map(|a| self.render_expr(a, view, in_prime, perm, locals))
                .collect();
            return format!("{}({})", op_def.name, arg_strs.join(", "));
        }
        if let OpBody::Expr(ref body) = op_def.body
            && op_def.params.len() == args.len()
            && !op_def.is_recursive
        {
            let mut inner_locals = locals.clone();
            let mut let_defs = Vec::with_capacity(args.len());
            for (param, arg) in op_def.params.iter().zip(args.iter()) {
                let pname = self.fresh_ident("a");
                let arg_str = self.render_expr(arg, view, in_prime, perm, locals);
                let_defs.push(format!("{pname} == {arg_str}"));
                inner_locals.insert(param.local, pname);
            }
            let body_str = self.render_expr(body, view, in_prime, perm, &inner_locals);
            return wrap_let_defs(&let_defs, &body_str);
        }
        let clean_name = op_def.name.rsplit('!').next().unwrap_or(&op_def.name);
        if args.is_empty() {
            clean_name.to_owned()
        } else {
            let arg_strs: Vec<String> = args
                .iter()
                .map(|a| self.render_expr(a, view, in_prime, perm, locals))
                .collect();
            format!("{clean_name}({})", arg_strs.join(", "))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn render_builtin(
        &mut self,
        op: BuiltinOp,
        args: &[HirExpr],
        view: &SetPredWireView,
        in_prime: bool,
        perm: Option<&Perm>,
        locals: &HashMap<LocalId, String>,
    ) -> String {
        if op == BuiltinOp::TLCModelValue
            && args.len() == 1
            && let HirExpr::Str(sid) = args[0]
        {
            let raw_name = self.intern.get_str(sid);
            let aid = self.intern.intern_atom(&raw_name);
            let mapped = perm.map_or(aid, |p| p.map_atom(aid));
            return self.record_atom(mapped);
        }
        if matches!(
            op,
            BuiltinOp::BagAdd
                | BuiltinOp::BagSub
                | BuiltinOp::BagLeq
                | BuiltinOp::BitwiseAnd
                | BuiltinOp::BitwiseOr
                | BuiltinOp::BitwiseXor
        ) && args.len() == 2
        {
            let sym = match op {
                BuiltinOp::BagAdd => "\\oplus",
                BuiltinOp::BagSub => "\\ominus",
                BuiltinOp::BagLeq => "\\sqsubseteq",
                BuiltinOp::BitwiseAnd => "&",
                BuiltinOp::BitwiseOr => "|",
                BuiltinOp::BitwiseXor => "^^",
                _ => unreachable!(),
            };
            return format!(
                "(({}) {sym} ({}))",
                self.render_expr(&args[0], view, in_prime, perm, locals),
                self.render_expr(&args[1], view, in_prime, perm, locals)
            );
        }
        if op == BuiltinOp::Infinity {
            self.uses_reals = true;
            return "Infinity".to_owned();
        }
        let name = builtin_op_name(op);
        if args.is_empty() {
            name.to_owned()
        } else {
            let arg_strs: Vec<String> = args
                .iter()
                .map(|a| self.render_expr(a, view, in_prime, perm, locals))
                .collect();
            format!("{name}({})", arg_strs.join(", "))
        }
    }
}

#[allow(clippy::too_many_lines)]
fn builtin_op_name(op: BuiltinOp) -> &'static str {
    match op {
        BuiltinOp::Cardinality => "Cardinality",
        BuiltinOp::IsFiniteSet => "IsFiniteSet",
        BuiltinOp::Len => "Len",
        BuiltinOp::Head => "Head",
        BuiltinOp::Tail => "Tail",
        BuiltinOp::Append => "Append",
        BuiltinOp::SubSeq => "SubSeq",
        BuiltinOp::SelectSeq => "SelectSeq",
        BuiltinOp::Seq => "Seq",
        BuiltinOp::Print => "Print",
        BuiltinOp::PrintT => "PrintT",
        BuiltinOp::Assert => "Assert",
        BuiltinOp::Permutations => "Permutations",
        BuiltinOp::RandomElement => "RandomElement",
        BuiltinOp::SortSeq => "SortSeq",
        BuiltinOp::ToString => "ToString",
        BuiltinOp::Any => "Any",
        BuiltinOp::TLCGet => "TLCGet",
        BuiltinOp::TLCSet => "TLCSet",
        BuiltinOp::JavaTime => "JavaTime",
        BuiltinOp::TLCEval => "TLCEval",
        BuiltinOp::TLCFP => "TLCFP",
        BuiltinOp::TLCDefer => "TLCDefer",
        BuiltinOp::IsABag => "IsABag",
        BuiltinOp::BagToSet => "BagToSet",
        BuiltinOp::SetToBag => "SetToBag",
        BuiltinOp::BagIn => "BagIn",
        BuiltinOp::BagAdd => "\\oplus",
        BuiltinOp::BagSub => "\\ominus",
        BuiltinOp::BagLeq => "\\sqsubseteq",
        BuiltinOp::BagUnion => "BagUnion",
        BuiltinOp::SubBag => "SubBag",
        BuiltinOp::BagOfAll => "BagOfAll",
        BuiltinOp::BagCardinality => "BagCardinality",
        BuiltinOp::CopiesIn => "CopiesIn",
        BuiltinOp::RandomSubset => "RandomSubset",
        BuiltinOp::RandomSetOfSubsets => "RandomSetOfSubsets",
        BuiltinOp::TestRandomSetOfSubsets => "TestRandomSetOfSubsets",
        BuiltinOp::Warshall => "Warshall",
        BuiltinOp::Cons => "Cons",
        BuiltinOp::SelectInSeq => "SelectInSeq",
        BuiltinOp::InsertAt => "InsertAt",
        BuiltinOp::Infinity => "Infinity",
        BuiltinOp::ToolboxTETrace => "_TETrace",
        BuiltinOp::ToolboxTEPosition => "_TEPosition",
        BuiltinOp::EmptyBag => "EmptyBag",
        BuiltinOp::RTBound => "RTBound",
        BuiltinOp::RTnow => "RTnow",
        BuiltinOp::MapThenFoldSet => "MapThenFoldSet",
        BuiltinOp::FoldSet => "FoldSet",
        BuiltinOp::Quantify => "Quantify",
        BuiltinOp::KSubset => "kSubset",
        BuiltinOp::ChooseUnique => "ChooseUnique",
        BuiltinOp::FoldBag => "FoldBag",
        BuiltinOp::MapThenFoldBag => "MapThenFoldBag",
        BuiltinOp::IsInjective => "IsInjective",
        BuiltinOp::AntiFunction => "AntiFunction",
        BuiltinOp::FoldFunction => "FoldFunction",
        BuiltinOp::FoldFunctionOnSet => "FoldFunctionOnSet",
        BuiltinOp::SetToSeq => "SetToSeq",
        BuiltinOp::SetToSeqs => "SetToSeqs",
        BuiltinOp::Contains => "Contains",
        BuiltinOp::SelectInSubSeq => "SelectInSubSeq",
        BuiltinOp::SelectLastInSeq => "SelectLastInSeq",
        BuiltinOp::SelectLastInSubSeq => "SelectLastInSubSeq",
        BuiltinOp::RemoveFirst => "RemoveFirst",
        BuiltinOp::RemoveFirstMatch => "RemoveFirstMatch",
        BuiltinOp::IsPrefix => "IsPrefix",
        BuiltinOp::IsStrictPrefix => "IsStrictPrefix",
        BuiltinOp::IsSuffix => "IsSuffix",
        BuiltinOp::IsStrictSuffix => "IsStrictSuffix",
        BuiltinOp::LongestCommonPrefix => "LongestCommonPrefix",
        BuiltinOp::FoldSeq => "FoldSeq",
        BuiltinOp::FoldLeft => "FoldLeft",
        BuiltinOp::FoldRight => "FoldRight",
        BuiltinOp::FoldLeftDomain => "FoldLeftDomain",
        BuiltinOp::FoldRightDomain => "FoldRightDomain",
        BuiltinOp::Suffixes => "Suffixes",
        BuiltinOp::AllSubSeqs => "AllSubSeqs",
        BuiltinOp::ReplaceFirstSubSeq => "ReplaceFirstSubSeq",
        BuiltinOp::ReplaceAllSubSeqs => "ReplaceAllSubSeqs",
        BuiltinOp::RelationTransitiveClosure => "TransitiveClosure",
        BuiltinOp::BitwiseAnd => "&",
        BuiltinOp::BitwiseOr => "|",
        BuiltinOp::BitwiseXor => "^^",
        BuiltinOp::BitwiseNot => "Not",
        BuiltinOp::BitwiseShiftR => "shiftR",
        BuiltinOp::CombinatoricsChoose => "choose",
        BuiltinOp::DyadicReduce => "Reduce",
        BuiltinOp::CausalOrder => "CausalOrder",
        BuiltinOp::GraphsSimplePath | BuiltinOp::UndirectedSimplePath => "SimplePath",
        BuiltinOp::GraphsAreConnectedIn | BuiltinOp::UndirectedAreConnectedIn => "AreConnectedIn",
        BuiltinOp::GraphsIsStronglyConnected => "IsStronglyConnected",
        BuiltinOp::UndirectedConnectedComponents => "ConnectedComponents",
        BuiltinOp::AssertEq => "AssertEq",
        BuiltinOp::AssertError => "AssertError",
        BuiltinOp::TLCNoOp => "TLCNoOp",
        BuiltinOp::TLCModelValue => "TLCModelValue",
        BuiltinOp::TLCGetOrDefault => "TLCGetOrDefault",
        BuiltinOp::Trace => "Trace",
        BuiltinOp::ToTrace => "ToTrace",
        BuiltinOp::CounterExample => "CounterExample",
        BuiltinOp::PickSuccessor => "PickSuccessor",
        BuiltinOp::TLCCache => "TLCCache",
        BuiltinOp::ToJson => "ToJson",
        BuiltinOp::ToJsonArray => "ToJsonArray",
        BuiltinOp::ToJsonObject => "ToJsonObject",
        BuiltinOp::JsonSerialize => "JsonSerialize",
        BuiltinOp::JsonDeserialize => "JsonDeserialize",
        BuiltinOp::NdJsonSerialize => "NdJsonSerialize",
        BuiltinOp::NdJsonDeserialize => "NdJsonDeserialize",
        BuiltinOp::ToCBOR => "ToCBOR",
        BuiltinOp::FromCBOR => "FromCBOR",
        BuiltinOp::CBORSerialize => "CBORSerialize",
        BuiltinOp::CBORDeserialize => "CBORDeserialize",
        BuiltinOp::IOSerialize => "IOSerialize",
        BuiltinOp::IODeserialize => "IODeserialize",
        BuiltinOp::Serialize => "Serialize",
        BuiltinOp::Deserialize => "Deserialize",
        BuiltinOp::IOExec => "IOExec",
        BuiltinOp::IOEnvExec => "IOEnvExec",
        BuiltinOp::IOExecTemplate => "IOExecTemplate",
        BuiltinOp::IOEnvExecTemplate => "IOEnvExecTemplate",
        BuiltinOp::IOEnv => "IOEnv",
        BuiltinOp::Atoi => "atoi",
        BuiltinOp::CSVWrite => "CSVWrite",
        BuiltinOp::CSVWriteRecord => "CSVWriteRecord",
        BuiltinOp::CSVRead => "CSVRead",
        BuiltinOp::CSVRecords => "CSVRecords",
        BuiltinOp::SVGElemToString => "SVGElemToString",
        BuiltinOp::NodeOfRingNetwork => "NodeOfRingNetwork",
        BuiltinOp::NodesOfDirectedMultiGraph => "NodesOfDirectedMultiGraph",
        BuiltinOp::PointOnLine => "PointOnLine",
        BuiltinOp::DotDiGraph => "DotDiGraph",
        BuiltinOp::ChiSquare => "ChiSquare",
    }
}

fn wrap_let_defs(defs: &[String], body: &str) -> String {
    if defs.is_empty() {
        body.to_owned()
    } else {
        format!("(LET {} IN {body})", defs.join(" "))
    }
}

fn perm_from_atom_pairs(pairs: &[(AtomId, AtomId)]) -> Option<Perm> {
    if pairs.is_empty() {
        return None;
    }
    let max_idx = pairs
        .iter()
        .flat_map(|(a, b)| [usize::from(a.0) + 1, usize::from(b.0) + 1])
        .max()
        .unwrap_or(0);
    let mut map: Vec<AtomId> = (0..max_idx)
        .map(|i| AtomId(u16::try_from(i).unwrap_or(0)))
        .collect();
    for &(orig, mapped) in pairs {
        map[usize::from(orig.0)] = mapped;
    }
    Some(Perm::from_mapping(map))
}

fn lookup_view_var(view: &SetPredWireView, var_idx: u16, in_prime: bool) -> Option<&Value> {
    let idx = usize::from(var_idx);
    match view {
        SetPredWireView::Complete { cur, next, .. } => {
            if in_prime {
                next.as_ref()
                    .and_then(|arr| arr.get(idx).and_then(Option::as_ref))
            } else {
                cur.get(idx).and_then(Option::as_ref)
            }
        }
        SetPredWireView::PartialInit(arr) => {
            if in_prime {
                None
            } else {
                arr.get(idx).and_then(Option::as_ref)
            }
        }
    }
}

fn is_tla_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn escape_tla_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}
