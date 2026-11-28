//! Runtime evaluation context (`RuntimeContext`) and complete HIR interpreter
//! evaluator (`HirEvaluator`) implementing [`eistla_ir::SpecEvaluator`].

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write as _;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use eistla_ir::value::ExceptPathKey;
use eistla_ir::{
    BinOp, Binder, BinderPattern, BuiltinOp, CfgFile, CfgValue, CompiledSpec, ConstBinding,
    ConstId, EvalContext, EvalError, EvalErrorKind, EvalResult, ExceptStep, ExternId, HirExpr,
    InternTable, LazySet, LocalId, LocalOpDef, OpBody, OpId, OpLevel, PartialState, Perm, Span,
    SpecEvaluator, State, StrId, Transition, UnaryOp, Value, VarId,
};

use crate::symmetry::SymmetryGroup;

const MAX_RECURSION_DEPTH: usize = 2048;
const MAX_PERMUTATIONS_ELEMS: usize = 9;

/// Runtime context binding `.cfg` `CONSTANT` directives, extern symbols
/// (such as `TraceData`), operator `lhs <- rhs` overrides, precomputed
/// zero-ary constant operators, `SYMMETRY` subgroup, and deterministic RNG.
pub struct RuntimeContext {
    spec: Arc<CompiledSpec>,
    intern: InternTable,
    cfg: CfgFile,
    op_overrides: Vec<OpId>,
    eff_levels: Vec<OpLevel>,
    const_values: Vec<Option<Value>>,
    extern_values: Vec<Option<Value>>,
    cached_const_ops: Vec<Option<Value>>,
    symmetry: Option<SymmetryGroup>,
    rng_state: AtomicU64,
}

impl RuntimeContext {
    /// Constructs a [`RuntimeContext`] from a compiled specification, parsed
    /// `.cfg` file, optional extern values keyed by [`ExternId`], and PRNG seed.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if a `.cfg` `CONSTANT` directive names an unknown
    /// symbol, has an arity mismatch or override cycle, or if `SYMMETRY` fails.
    ///
    /// # Panics
    ///
    /// Panics if the specification declares more than `u16::MAX` operators.
    pub fn new(
        spec: Arc<CompiledSpec>,
        cfg: CfgFile,
        extern_values: impl IntoIterator<Item = (ExternId, Value)>,
        seed: u64,
    ) -> EvalResult<Self> {
        let str_refs: Vec<&str> = spec.strings.iter().map(String::as_str).collect();
        let atom_refs: Vec<&str> = spec.declared_atoms.iter().map(String::as_str).collect();
        let intern = InternTable::from_seeded(&str_refs, &atom_refs);

        let mut extern_slots = vec![None; max_extern_len(&spec)];
        for (eid, val) in extern_values {
            let idx = usize::from(eid.0);
            if idx >= extern_slots.len() {
                extern_slots.resize(idx + 1, None);
            }
            extern_slots[idx] = Some(val);
        }

        let empty_names = HashMap::new();
        Self::init_internal(spec, cfg, intern, extern_slots, &empty_names, seed, true)
    }

    fn build_extern_slots(
        spec: &CompiledSpec,
        extern_by_name: &HashMap<String, Value>,
    ) -> Vec<Option<Value>> {
        let mut extern_slots = vec![None; max_extern_len(spec)];
        for ext_mod in &spec.extern_modules {
            for (eid, _, name) in &ext_mod.symbols {
                if let Some(val) = extern_by_name.get(name) {
                    let idx = usize::from(eid.0);
                    if idx >= extern_slots.len() {
                        extern_slots.resize(idx + 1, None);
                    }
                    extern_slots[idx] = Some(val.clone());
                }
            }
        }
        extern_slots
    }

    /// Binds extern module symbol values by symbol name (for example loaded
    /// from `TraceData.tla`) using the specification's [`eistla_ir::ExternModuleDecl`]s
    /// and a caller-supplied [`InternTable`] (which may include strings/atoms
    /// interned while lowering external modules).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if context initialization fails.
    pub fn with_extern_and_intern(
        spec: Arc<CompiledSpec>,
        cfg: CfgFile,
        intern: InternTable,
        extern_by_name: &HashMap<String, Value>,
        seed: u64,
    ) -> EvalResult<Self> {
        let extern_slots = Self::build_extern_slots(&spec, extern_by_name);
        Self::init_internal(spec, cfg, intern, extern_slots, extern_by_name, seed, true)
    }

    /// Initializes a temporary evaluation context used while loading and
    /// evaluating external modules (such as `TraceData.tla`), before `<-`
    /// constant substitutions referencing those externals can be applied.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if context initialization fails.
    pub fn for_extern_pre_eval(
        spec: Arc<CompiledSpec>,
        cfg: CfgFile,
        intern: InternTable,
        extern_by_name: &HashMap<String, Value>,
        seed: u64,
    ) -> EvalResult<Self> {
        let extern_slots = Self::build_extern_slots(&spec, extern_by_name);
        Self::init_internal(spec, cfg, intern, extern_slots, extern_by_name, seed, false)
    }

    /// Binds extern module symbol values by symbol name (for example loaded
    /// from `TraceData.tla`) using the specification's [`eistla_ir::ExternModuleDecl`]s.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if context initialization fails.
    pub fn with_extern_names(
        spec: Arc<CompiledSpec>,
        cfg: CfgFile,
        extern_by_name: &HashMap<String, Value>,
        seed: u64,
    ) -> EvalResult<Self> {
        let str_refs: Vec<&str> = spec.strings.iter().map(String::as_str).collect();
        let atom_refs: Vec<&str> = spec.declared_atoms.iter().map(String::as_str).collect();
        let intern = InternTable::from_seeded(&str_refs, &atom_refs);
        Self::with_extern_and_intern(spec, cfg, intern, extern_by_name, seed)
    }

    fn init_internal(
        spec: Arc<CompiledSpec>,
        cfg: CfgFile,
        intern: InternTable,
        extern_slots: Vec<Option<Value>>,
        extern_by_name: &HashMap<String, Value>,
        seed: u64,
        check_missing_constants: bool,
    ) -> EvalResult<Self> {
        let num_ops = spec.ops.len();
        let (const_values, op_overrides) =
            apply_cfg_bindings(&spec, &cfg, &intern, extern_by_name)?;
        let eff_levels = compute_effective_levels(&spec, &op_overrides);
        for (idx, op_def) in spec.ops.iter().enumerate() {
            let resolved = op_overrides[idx];
            if matches!(op_def.body, OpBody::Constant(_))
                && op_def.params.is_empty()
                && resolved != op_def.id
                && eff_levels[usize::from(resolved.0)] > OpLevel::Constant
            {
                return Err(EvalError::new(
                    EvalErrorKind::ConfigError {
                        message: format!(
                            "Constant `{}` cannot be substituted by non-constant operator `{}`",
                            op_def.name,
                            spec.op(resolved).name
                        ),
                    },
                    op_def.span,
                ));
            }
        }
        if check_missing_constants {
            for cdecl in &spec.constants {
                if matches!(spec.op(cdecl.op_id).body, OpBody::Constant(_))
                    && const_values[usize::from(cdecl.id.0)].is_none()
                    && op_overrides[usize::from(cdecl.op_id.0)] == cdecl.op_id
                {
                    return Err(EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!(
                                "The constant parameter {} is not assigned a value by the configuration file.",
                                cdecl.name
                            ),
                        },
                        cdecl.span,
                    ));
                }
            }
        }
        let init_seed = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };

        let mut ctx = Self {
            spec,
            intern,
            cfg,
            op_overrides,
            eff_levels,
            const_values,
            extern_values: extern_slots,
            cached_const_ops: vec![None; num_ops],
            symmetry: None,
            rng_state: AtomicU64::new(init_seed),
        };

        ctx.precompute_const_ops();
        ctx.init_symmetry()?;

        Ok(ctx)
    }

    /// Returns a reference to the compiled specification.
    #[must_use]
    pub fn spec(&self) -> &CompiledSpec {
        &self.spec
    }

    /// Returns the loaded [`SymmetryGroup`] if `SYMMETRY` is configured.
    #[must_use]
    pub const fn symmetry_group(&self) -> Option<&SymmetryGroup> {
        self.symmetry.as_ref()
    }

    pub(crate) fn op_overrides(&self) -> &[OpId] {
        &self.op_overrides
    }

    pub(crate) fn eff_levels(&self) -> &[OpLevel] {
        &self.eff_levels
    }

    pub(crate) fn const_values_raw(&self) -> &[Option<Value>] {
        &self.const_values
    }

    pub(crate) fn extern_values_raw(&self) -> &[Option<Value>] {
        &self.extern_values
    }

    pub(crate) fn cached_const_ops_raw(&self) -> &[Option<Value>] {
        &self.cached_const_ops
    }

    pub(crate) fn next_rng_u64(&self) -> u64 {
        self.next_u64()
    }

    fn precompute_const_ops(&mut self) {
        let side_effects = compute_observable_const_side_effect_ops(&self.spec, &self.op_overrides);
        let eval = HirEvaluator::new(Arc::clone(&self.spec));

        for (idx, &has_side_effect) in side_effects.iter().enumerate().take(self.spec.ops.len()) {
            let op_def = &self.spec.ops[idx];
            let resolved = self.op_overrides[idx];
            if resolved != op_def.id {
                continue;
            }
            if !op_def.params.is_empty()
                || op_def.is_recursive
                || self.eff_levels[idx] != OpLevel::Constant
                || has_side_effect
            {
                continue;
            }
            if matches!(op_def.body, OpBody::Expr(_)) {
                // Unused constant-level operators (e.g. `WriterChildLog` when
                // `WriterNames = {}`) may legitimately fail if evaluated out of
                // context; skip caching those so errors surface only if called.
                if let Ok(val) = eval.eval_op(self, op_def.id, &[], None, false, &[]) {
                    self.cached_const_ops[idx] = Some(val);
                }
            }
        }
    }

    fn init_symmetry(&mut self) -> EvalResult<()> {
        let Some(sym_name) = self.cfg.symmetry.clone() else {
            return Ok(());
        };
        let Some(sym_op) = self.spec.find_op(&sym_name) else {
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {
                    message: format!("SYMMETRY operator `{sym_name}` not found in specification"),
                },
                Span::default(),
            ));
        };
        if !sym_op.params.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {
                    message: format!("SYMMETRY operator `{sym_name}` must take zero arguments"),
                },
                sym_op.span,
            ));
        }
        let eval = HirEvaluator::new(Arc::clone(&self.spec));
        let sym_val = eval.eval_op(self, sym_op.id, &[], None, false, &[])?;
        let num_atoms = self.intern.all_atoms().len();
        let group = SymmetryGroup::from_tla_set(&sym_val, num_atoms, sym_op.span)?;
        self.symmetry = Some(group);
        Ok(())
    }

    fn next_u64(&self) -> u64 {
        let mut prev = self.rng_state.load(Ordering::Relaxed);
        loop {
            let mut z = prev.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let next = z ^ (z >> 31);
            match self.rng_state.compare_exchange_weak(
                prev,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
    }
}

impl EvalContext for RuntimeContext {
    fn intern(&self) -> &InternTable {
        &self.intern
    }

    fn cfg(&self) -> &CfgFile {
        &self.cfg
    }

    fn resolve_op(&self, op: OpId) -> OpId {
        self.op_overrides
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(op)
    }

    fn const_value(&self, cid: ConstId) -> Option<&Value> {
        self.const_values
            .get(usize::from(cid.0))
            .and_then(Option::as_ref)
    }

    fn extern_value(&self, eid: ExternId) -> Option<&Value> {
        self.extern_values
            .get(usize::from(eid.0))
            .and_then(Option::as_ref)
    }

    fn cached_const_op(&self, op: OpId) -> Option<&Value> {
        self.cached_const_ops
            .get(usize::from(op.0))
            .and_then(Option::as_ref)
    }

    fn symmetry_perms(&self) -> &[Perm] {
        self.symmetry.as_ref().map_or(&[], SymmetryGroup::perms)
    }

    fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
        if !state.0.iter().any(Value::has_lazy_set) {
            return match &self.symmetry {
                Some(group) => group.canonical_fp128(state),
                None => state.fingerprint128(),
            };
        }
        let canon_vals = state
            .0
            .iter()
            .map(|v| v.canonicalize_finite_lazy_sets(Span::default()))
            .collect::<EvalResult<Vec<_>>>()?;
        let canon = State(canon_vals.into_boxed_slice());
        match &self.symmetry {
            Some(group) => group.canonical_fp128(&canon),
            None => canon.fingerprint128(),
        }
    }

    fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value> {
        if items.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "RandomElement applied to empty set".to_owned(),
                },
                span,
            ));
        }
        let r = self.next_u64();
        let idx = usize::try_from(r % (items.len() as u64)).unwrap_or(0);
        Ok(items[idx].clone())
    }

    fn op_is_const(&self, _spec: &CompiledSpec, op: OpId) -> bool {
        self.eff_levels
            .get(usize::from(op.0))
            .is_some_and(|&lvl| lvl == OpLevel::Constant)
    }

    fn op_is_state_or_const(&self, _spec: &CompiledSpec, op: OpId) -> bool {
        self.eff_levels
            .get(usize::from(op.0))
            .is_none_or(|&lvl| lvl <= OpLevel::State)
    }
}

fn apply_cfg_bindings(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    intern: &InternTable,
    extern_by_name: &HashMap<String, Value>,
) -> EvalResult<(Vec<Option<Value>>, Vec<OpId>)> {
    let num_ops = spec.ops.len();
    let mut op_overrides: Vec<OpId> = (0..num_ops)
        .map(|i| OpId(u16::try_from(i).expect("OpId fits u16")))
        .collect();
    let mut const_values = vec![None; spec.constants.len()];

    for binding in &cfg.constants {
        match binding {
            ConstBinding::Assign { lhs, value, line } => {
                let Some(cdecl) = spec.find_const(lhs) else {
                    return Err(EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!(
                                "Unknown constant `{lhs}` in CONSTANT directive on line {line}"
                            ),
                        },
                        Span::default(),
                    ));
                };
                if !spec.op(cdecl.op_id).params.is_empty() {
                    return Err(EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!(
                                "Higher-order constant `{lhs}` cannot be assigned a value on line {line}"
                            ),
                        },
                        cdecl.span,
                    ));
                }
                const_values[usize::from(cdecl.id.0)] =
                    Some(eval_cfg_value(value, intern, cdecl.span)?);
            }
            ConstBinding::Substitute { lhs, rhs, line } => {
                apply_substitute_binding(
                    spec,
                    lhs,
                    rhs,
                    *line,
                    extern_by_name,
                    &mut op_overrides,
                    &mut const_values,
                )?;
            }
        }
    }

    let raw_overrides = op_overrides.clone();
    for (i, slot) in op_overrides.iter_mut().enumerate() {
        let mut cur = raw_overrides[i];
        let mut steps = 0usize;
        while raw_overrides[usize::from(cur.0)] != cur {
            cur = raw_overrides[usize::from(cur.0)];
            steps += 1;
            if steps > num_ops {
                return Err(EvalError::new(
                    EvalErrorKind::ConfigError {
                        message: format!(
                            "Cyclic operator override involving `{}`",
                            spec.ops[i].name
                        ),
                    },
                    spec.ops[i].span,
                ));
            }
        }
        *slot = cur;
    }

    Ok((const_values, op_overrides))
}

fn apply_substitute_binding(
    spec: &CompiledSpec,
    lhs: &str,
    rhs: &str,
    line: u32,
    extern_by_name: &HashMap<String, Value>,
    op_overrides: &mut [OpId],
    const_values: &mut [Option<Value>],
) -> EvalResult<()> {
    let Some(lhs_op) = spec.find_op(lhs) else {
        return Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: format!(
                    "Unknown operator or constant `{lhs}` on left-hand side of `<-` on line {line}"
                ),
            },
            Span::default(),
        ));
    };
    if let Some(rhs_op) = spec.find_op(rhs) {
        if lhs_op.params.len() != rhs_op.params.len() {
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {
                    message: format!(
                        "Arity mismatch in `{lhs} <- {rhs}` on line {line}: {} vs {}",
                        lhs_op.params.len(),
                        rhs_op.params.len()
                    ),
                },
                lhs_op.span,
            ));
        }
        op_overrides[usize::from(lhs_op.id.0)] = rhs_op.id;
        return Ok(());
    }
    if let Some(ext_val) = extern_by_name.get(rhs) {
        if !lhs_op.params.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::ConfigError {
                    message: format!(
                        "Arity mismatch in `{lhs} <- {rhs}` on line {line}: {} vs 0",
                        lhs_op.params.len(),
                    ),
                },
                lhs_op.span,
            ));
        }
        if let OpBody::Constant(cid) = lhs_op.body {
            const_values[usize::from(cid.0)] = Some(ext_val.clone());
            return Ok(());
        }
        return Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: format!(
                    "Operator `{lhs}` on left-hand side of `<- {rhs}` cannot be bound to an external value on line {line}"
                ),
            },
            lhs_op.span,
        ));
    }
    Err(EvalError::new(
        EvalErrorKind::ConfigError {
            message: format!("Unknown operator `{rhs}` on right-hand side of `<-` on line {line}"),
        },
        Span::default(),
    ))
}

fn max_extern_len(spec: &CompiledSpec) -> usize {
    let mut max_id = 0usize;
    for m in &spec.extern_modules {
        for (eid, _, _) in &m.symbols {
            max_id = max_id.max(usize::from(eid.0) + 1);
        }
    }
    for op in &spec.ops {
        if let OpBody::Extern(eid) = op.body {
            max_id = max_id.max(usize::from(eid.0) + 1);
        }
    }
    max_id
}

fn eval_cfg_value(val: &CfgValue, intern: &InternTable, span: Span) -> EvalResult<Value> {
    match val {
        CfgValue::Int(n) => Ok(Value::Int(*n)),
        CfgValue::Bool(b) => Ok(Value::Bool(*b)),
        CfgValue::Str(s) => Ok(Value::Str(intern.intern_str(s))),
        CfgValue::ModelValue(a) => Ok(Value::Atom(intern.intern_atom(a))),
        CfgValue::Set(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_cfg_value(item, intern, span)?);
            }
            Value::make_set(out, span)
        }
        CfgValue::Tuple(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_cfg_value(item, intern, span)?);
            }
            Ok(Value::Seq(Arc::from(out)))
        }
        CfgValue::Record(fields) => {
            let mut out = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                out.push((intern.intern_str(k), eval_cfg_value(v, intern, span)?));
            }
            Ok(Value::make_record(out))
        }
    }
}

fn compute_effective_levels(spec: &CompiledSpec, overrides: &[OpId]) -> Vec<OpLevel> {
    let mut levels: Vec<OpLevel> = spec.ops.iter().map(|o| o.level).collect();
    for _ in 0..=spec.ops.len() {
        let mut changed = false;
        for idx in 0..spec.ops.len() {
            let target = usize::from(overrides[idx].0);
            let next_lvl = match &spec.ops[target].body {
                OpBody::Expr(expr) => expr_level_with(&levels, overrides, expr),
                OpBody::Constant(_) | OpBody::Extern(_) => OpLevel::Constant,
            };
            if next_lvl != levels[idx] {
                levels[idx] = next_lvl;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    levels
}

#[allow(clippy::too_many_lines)]
fn visit_hir_children<F>(expr: &HirExpr, f: &mut F)
where
    F: FnMut(&HirExpr),
{
    match expr {
        HirExpr::Bool(_)
        | HirExpr::Int(_)
        | HirExpr::Str(_)
        | HirExpr::BuiltinSet(_)
        | HirExpr::StateVar { .. }
        | HirExpr::LocalVar { .. }
        | HirExpr::Const { .. }
        | HirExpr::OpRef { .. } => {}
        HirExpr::OpCall { args, .. }
        | HirExpr::LocalCall { args, .. }
        | HirExpr::Builtin { args, .. }
        | HirExpr::And(args, _)
        | HirExpr::Or(args, _)
        | HirExpr::SetEnum(args, _)
        | HirExpr::Cross(args, _)
        | HirExpr::Tuple(args, _) => args.iter().for_each(f),
        HirExpr::Lambda { body, .. }
        | HirExpr::UnaryOp { expr: body, .. }
        | HirExpr::Not(body, _)
        | HirExpr::Subset(body, _)
        | HirExpr::BigUnion(body, _)
        | HirExpr::Domain(body, _)
        | HirExpr::FieldAccess { record: body, .. }
        | HirExpr::Prime(body, _)
        | HirExpr::Unchanged(body, _)
        | HirExpr::Enabled(body, _)
        | HirExpr::Always(body, _)
        | HirExpr::Eventually(body, _) => f(body),
        HirExpr::Implies(a, b, _)
        | HirExpr::Iff(a, b, _)
        | HirExpr::BinOp { lhs: a, rhs: b, .. }
        | HirExpr::FuncSet {
            domain: a,
            codomain: b,
            ..
        }
        | HirExpr::LeadsTo(a, b, _)
        | HirExpr::BoxAction {
            action: a, vars: b, ..
        }
        | HirExpr::WeakFairness {
            vars: a, action: b, ..
        }
        | HirExpr::StrongFairness {
            vars: a, action: b, ..
        } => {
            f(a);
            f(b);
        }
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            f(cond);
            f(then_br);
            f(else_br);
        }
        HirExpr::Case { arms, other, .. } => {
            for (c, b) in arms {
                f(c);
                f(b);
            }
            if let Some(o) = other {
                f(o);
            }
        }
        HirExpr::Let { defs, body, .. } => {
            for d in defs {
                f(&d.body);
            }
            f(body);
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
                f(&b.set);
            }
            f(body);
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            f(&binder.set);
            f(body);
        }
        HirExpr::FuncApp { func, args, .. } => {
            f(func);
            args.iter().for_each(f);
        }
        HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) => {
            for (_, e) in fields {
                f(e);
            }
        }
        HirExpr::Except { base, updates, .. } => {
            f(base);
            for u in updates {
                f(&u.value);
                for step in &u.path {
                    if let ExceptStep::Index(es) = step {
                        es.iter().for_each(&mut *f);
                    }
                }
            }
        }
    }
}

fn expr_level_with(levels: &[OpLevel], overrides: &[OpId], expr: &HirExpr) -> OpLevel {
    let mut lvl = match expr {
        HirExpr::StateVar { .. } | HirExpr::Enabled(_, _) => OpLevel::State,
        HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) => OpLevel::Action,
        HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => OpLevel::Temporal,
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let resolved = overrides[usize::from(op.0)];
            levels[usize::from(resolved.0)]
        }
        _ => OpLevel::Constant,
    };
    visit_hir_children(expr, &mut |child| {
        lvl = lvl.max(expr_level_with(levels, overrides, child));
    });
    lvl
}

pub(crate) fn compute_side_effect_ops(spec: &CompiledSpec, overrides: &[OpId]) -> Vec<bool> {
    compute_op_side_effect_flags(spec, overrides, true)
}

pub(crate) fn compute_observable_const_side_effect_ops(
    spec: &CompiledSpec,
    overrides: &[OpId],
) -> Vec<bool> {
    compute_op_side_effect_flags(spec, overrides, false)
}

fn compute_op_side_effect_flags(
    spec: &CompiledSpec,
    overrides: &[OpId],
    include_random: bool,
) -> Vec<bool> {
    let mut flags = vec![false; spec.ops.len()];
    for _ in 0..=spec.ops.len() {
        let mut changed = false;
        for idx in 0..spec.ops.len() {
            let target = usize::from(overrides[idx].0);
            let next = match &spec.ops[target].body {
                OpBody::Expr(expr) => {
                    expr_has_side_effect_with(&flags, overrides, expr, include_random)
                }
                OpBody::Constant(_) | OpBody::Extern(_) => false,
            };
            if next && !flags[idx] {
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

pub(crate) fn expr_has_side_effect(flags: &[bool], overrides: &[OpId], expr: &HirExpr) -> bool {
    expr_has_side_effect_with(flags, overrides, expr, true)
}

fn expr_has_side_effect_with(
    flags: &[bool],
    overrides: &[OpId],
    expr: &HirExpr,
    include_random: bool,
) -> bool {
    let mut found = match expr {
        HirExpr::Builtin { op, .. } => {
            matches!(op, BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert)
                || (include_random && *op == BuiltinOp::RandomElement)
        }
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            flags[usize::from(overrides[usize::from(op.0)].0)]
        }
        _ => false,
    };
    if !found {
        visit_hir_children(expr, &mut |child| {
            if !found && expr_has_side_effect_with(flags, overrides, child, include_random) {
                found = true;
            }
        });
    }
    found
}

pub(crate) fn spec_uses_random_element(spec: &CompiledSpec, overrides: &[OpId]) -> bool {
    overrides.iter().any(|&resolved| {
        matches!(
            &spec.op(resolved).body,
            OpBody::Expr(expr) if expr_has_random_element(expr)
        )
    })
}

fn expr_has_random_element(expr: &HirExpr) -> bool {
    let mut found = matches!(
        expr,
        HirExpr::Builtin {
            op: BuiltinOp::RandomElement,
            ..
        }
    );
    if !found {
        visit_hir_children(expr, &mut |child| {
            if !found && expr_has_random_element(child) {
                found = true;
            }
        });
    }
    found
}

/// Computes `(unskippable, read_vars_mask)` for every operator post-`.cfg`-overrides.
pub(crate) fn compute_op_read_vars(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
) -> Vec<(bool, u128)> {
    compute_op_read_vars_inner(spec, overrides, side_effects, false)
}

fn compute_op_read_vars_inner(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
    allow_action: bool,
) -> Vec<(bool, u128)> {
    let num_vars = spec.vars.len();
    let too_many_vars = num_vars > 128;
    let mut state: Vec<(bool, u128)> = vec![(too_many_vars, 0); spec.ops.len()];
    for _ in 0..=spec.ops.len() {
        let mut changed = false;
        for idx in 0..spec.ops.len() {
            let target = usize::from(overrides[idx].0);
            let (unskippable, mask) = if side_effects[idx] || too_many_vars {
                (true, 0)
            } else {
                match &spec.ops[target].body {
                    OpBody::Expr(expr) => expr_read_vars_mask_inner(
                        overrides,
                        side_effects,
                        &state,
                        num_vars,
                        expr,
                        allow_action,
                    ),
                    OpBody::Constant(_) | OpBody::Extern(_) => (false, 0),
                }
            };
            if (unskippable, mask) != state[idx] {
                state[idx] = (unskippable, mask);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    state
}

pub(crate) fn expr_read_vars_mask(
    overrides: &[OpId],
    side_effects: &[bool],
    op_state: &[(bool, u128)],
    num_vars: usize,
    expr: &HirExpr,
) -> (bool, u128) {
    expr_read_vars_mask_inner(overrides, side_effects, op_state, num_vars, expr, false)
}

pub(crate) fn expr_all_read_vars_mask(
    overrides: &[OpId],
    side_effects: &[bool],
    op_all_read: &[(bool, u128)],
    num_vars: usize,
    expr: &HirExpr,
) -> (bool, u128) {
    expr_read_vars_mask_inner(overrides, side_effects, op_all_read, num_vars, expr, true)
}

fn expr_read_vars_mask_inner(
    overrides: &[OpId],
    side_effects: &[bool],
    op_state: &[(bool, u128)],
    num_vars: usize,
    expr: &HirExpr,
    allow_action: bool,
) -> (bool, u128) {
    if num_vars > 128 {
        return (true, 0);
    }
    if allow_action && let HirExpr::Prime(inner, _) | HirExpr::Unchanged(inner, _) = expr {
        return expr_all_vars_in_prime_mask(overrides, side_effects, op_state, num_vars, inner);
    }
    let mut unskippable = false;
    let mut mask = 0u128;
    match expr {
        HirExpr::StateVar { var, .. } => {
            if var.0 < 128 {
                mask |= 1u128 << u32::from(var.0);
            } else {
                unskippable = true;
            }
        }
        HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) => {
            if !allow_action {
                unskippable = true;
            }
        }
        HirExpr::Builtin {
            op: BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert | BuiltinOp::RandomElement,
            ..
        }
        | HirExpr::Enabled(_, _)
        | HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => {
            unskippable = true;
        }
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            if side_effects[r] {
                unskippable = true;
            } else {
                let (u, m) = op_state[r];
                unskippable |= u;
                mask |= m;
            }
        }
        _ => {}
    }
    visit_hir_children(expr, &mut |child| {
        let (cu, cm) = expr_read_vars_mask_inner(
            overrides,
            side_effects,
            op_state,
            num_vars,
            child,
            allow_action,
        );
        unskippable |= cu;
        mask |= cm;
    });
    (unskippable, mask)
}

fn expr_all_vars_in_prime_mask(
    overrides: &[OpId],
    side_effects: &[bool],
    op_all_read: &[(bool, u128)],
    num_vars: usize,
    expr: &HirExpr,
) -> (bool, u128) {
    if num_vars > 128 {
        return (true, 0);
    }
    let mut unskippable = false;
    let mut mask = 0u128;
    match expr {
        HirExpr::StateVar { var, .. } => {
            if var.0 < 128 {
                mask |= 1u128 << u32::from(var.0);
            } else {
                unskippable = true;
            }
        }
        HirExpr::LocalVar { .. }
        | HirExpr::LocalCall { .. }
        | HirExpr::Lambda { .. }
        | HirExpr::Enabled(_, _)
        | HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. }
        | HirExpr::Builtin {
            op: BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert | BuiltinOp::RandomElement,
            ..
        } => {
            unskippable = true;
        }
        HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            if side_effects[r] {
                unskippable = true;
            } else {
                let (u, m) = op_all_read[r];
                unskippable |= u;
                mask |= m;
            }
        }
        _ => {}
    }
    visit_hir_children(expr, &mut |child| {
        let (cu, cm) =
            expr_all_vars_in_prime_mask(overrides, side_effects, op_all_read, num_vars, child);
        unskippable |= cu;
        mask |= cm;
    });
    (unskippable, mask)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StutterLit {
    Bool(bool),
    Int(i64),
    Str(StrId),
}

const fn stutter_var(expr: &HirExpr) -> Option<VarId> {
    match expr {
        HirExpr::StateVar { var, .. } => Some(*var),
        HirExpr::Prime(inner, _) => match &**inner {
            HirExpr::StateVar { var, .. } => Some(*var),
            _ => None,
        },
        _ => None,
    }
}

const fn stutter_lit(expr: &HirExpr) -> Option<StutterLit> {
    match expr {
        HirExpr::Bool(b) => Some(StutterLit::Bool(*b)),
        HirExpr::Int(n) => Some(StutterLit::Int(*n)),
        HirExpr::Str(s) => Some(StutterLit::Str(*s)),
        _ => None,
    }
}

/// Evaluates whether `expr` is error-free and provably `FALSE` when evaluated on a stutter transition
/// `(cur, cur)` given already-known error-free `var == lit` equalities from earlier conjuncts.
enum StutterConj {
    FalseErrorFree,
    BoolErrorFree,
    Unknown,
}

fn eval_stutter_cmp(
    op: BinOp,
    lhs: &HirExpr,
    rhs: &HirExpr,
    eqs: &mut Vec<(VarId, StutterLit)>,
) -> StutterConj {
    match op {
        BinOp::Neq => {
            if let (Some(lv), Some(rv)) = (stutter_var(lhs), stutter_var(rhs)) {
                return if lv == rv {
                    StutterConj::FalseErrorFree
                } else {
                    StutterConj::BoolErrorFree
                };
            }
            if let Some((v, lit)) = stutter_var(lhs)
                .zip(stutter_lit(rhs))
                .or_else(|| stutter_var(rhs).zip(stutter_lit(lhs)))
            {
                if eqs.iter().any(|&(ev, elit)| ev == v && elit == lit) {
                    return StutterConj::FalseErrorFree;
                }
                return StutterConj::BoolErrorFree;
            }
            if let (Some(la), Some(lb)) = (stutter_lit(lhs), stutter_lit(rhs)) {
                return if la == lb {
                    StutterConj::FalseErrorFree
                } else {
                    StutterConj::BoolErrorFree
                };
            }
            StutterConj::Unknown
        }
        BinOp::Eq => {
            if let (Some(lv), Some(rv)) = (stutter_var(lhs), stutter_var(rhs)) {
                if lv == rv {
                    return StutterConj::BoolErrorFree;
                }
                if let (Some((_, l1)), Some((_, l2))) = (
                    eqs.iter().find(|&&(ev, _)| ev == lv).copied(),
                    eqs.iter().find(|&&(ev, _)| ev == rv).copied(),
                ) && l1 != l2
                {
                    return StutterConj::FalseErrorFree;
                }
                return StutterConj::BoolErrorFree;
            }
            if let Some((v, lit)) = stutter_var(lhs)
                .zip(stutter_lit(rhs))
                .or_else(|| stutter_var(rhs).zip(stutter_lit(lhs)))
            {
                if eqs.iter().any(|&(ev, elit)| ev == v && elit != lit) {
                    return StutterConj::FalseErrorFree;
                }
                if !eqs.iter().any(|&(ev, _)| ev == v) {
                    eqs.push((v, lit));
                }
                return StutterConj::BoolErrorFree;
            }
            if let (Some(la), Some(lb)) = (stutter_lit(lhs), stutter_lit(rhs)) {
                return if la == lb {
                    StutterConj::BoolErrorFree
                } else {
                    StutterConj::FalseErrorFree
                };
            }
            StutterConj::Unknown
        }
        _ => StutterConj::Unknown,
    }
}

fn eval_stutter_conj(
    spec: &CompiledSpec,
    overrides: &[OpId],
    expr: &HirExpr,
    eqs: &mut Vec<(VarId, StutterLit)>,
    depth: usize,
) -> StutterConj {
    if depth > 32 {
        return StutterConj::Unknown;
    }
    match expr {
        HirExpr::Bool(false) => StutterConj::FalseErrorFree,
        HirExpr::Bool(true) => StutterConj::BoolErrorFree,
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let resolved = overrides[usize::from(op.0)];
            let def = spec.op(resolved);
            if def.is_recursive {
                return StutterConj::Unknown;
            }
            if let OpBody::Expr(inner) = &def.body {
                eval_stutter_conj(spec, overrides, inner, eqs, depth + 1)
            } else {
                StutterConj::Unknown
            }
        }
        HirExpr::BinOp {
            op: op @ (BinOp::Neq | BinOp::Eq),
            lhs,
            rhs,
            ..
        } => eval_stutter_cmp(*op, lhs, rhs, eqs),
        HirExpr::And(items, _) => {
            let mut all_bool = true;
            for it in items {
                match eval_stutter_conj(spec, overrides, it, eqs, depth + 1) {
                    StutterConj::FalseErrorFree => return StutterConj::FalseErrorFree,
                    StutterConj::BoolErrorFree => {}
                    StutterConj::Unknown => {
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_bool {
                StutterConj::BoolErrorFree
            } else {
                StutterConj::Unknown
            }
        }
        HirExpr::Or(items, _) => {
            let mut all_false = true;
            let mut all_bool = true;
            for it in items {
                let mut branch_eqs = eqs.clone();
                match eval_stutter_conj(spec, overrides, it, &mut branch_eqs, depth + 1) {
                    StutterConj::FalseErrorFree => {}
                    StutterConj::BoolErrorFree => all_false = false,
                    StutterConj::Unknown => {
                        all_false = false;
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_false {
                StutterConj::FalseErrorFree
            } else if all_bool {
                StutterConj::BoolErrorFree
            } else {
                StutterConj::Unknown
            }
        }
        _ => StutterConj::Unknown,
    }
}

/// Returns `true` if the action body of `[][A]_v` is statically guaranteed to evaluate
/// to error-free `TRUE` on every stutter transition `(cur, cur)`.
pub(crate) fn expr_is_provably_reflexive_on_stutter(
    spec: &CompiledSpec,
    overrides: &[OpId],
    expr: &HirExpr,
) -> bool {
    expr_is_provably_reflexive_depth(spec, overrides, expr, 0)
}

fn expr_is_provably_reflexive_depth(
    spec: &CompiledSpec,
    overrides: &[OpId],
    expr: &HirExpr,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    match expr {
        HirExpr::Bool(true) => true,
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let resolved = overrides[usize::from(op.0)];
            let def = spec.op(resolved);
            !def.is_recursive
                && matches!(&def.body, OpBody::Expr(inner) if expr_is_provably_reflexive_depth(spec, overrides, inner, depth + 1))
        }
        HirExpr::And(items, _) => items
            .iter()
            .all(|it| expr_is_provably_reflexive_depth(spec, overrides, it, depth + 1)),
        HirExpr::Implies(lhs, rhs, _) => {
            let mut eqs = Vec::new();
            match eval_stutter_conj(spec, overrides, lhs, &mut eqs, depth + 1) {
                StutterConj::FalseErrorFree => true,
                StutterConj::BoolErrorFree => {
                    expr_is_provably_reflexive_depth(spec, overrides, rhs, depth + 1)
                }
                StutterConj::Unknown => false,
            }
        }
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs,
            rhs,
            ..
        } => matches!((stutter_var(lhs), stutter_var(rhs)), (Some(a), Some(b)) if a == b),
        _ => false,
    }
}

const fn domain_stutter_target_var(expr: &HirExpr) -> Option<VarId> {
    match expr {
        HirExpr::Domain(inner, _) => stutter_var(inner),
        _ => None,
    }
}

fn set_diff_stutters_empty(expr: &HirExpr) -> Option<VarId> {
    let HirExpr::BinOp {
        op: BinOp::SetDiff,
        lhs,
        rhs,
        ..
    } = expr
    else {
        return None;
    };
    if let (Some(vl), Some(vr)) = (
        domain_stutter_target_var(lhs),
        domain_stutter_target_var(rhs),
    ) && vl == vr
    {
        return Some(vl);
    }
    if let (Some(vl), Some(vr)) = (stutter_var(lhs), stutter_var(rhs))
        && vl == vr
    {
        return Some(vl);
    }
    None
}

fn is_var_indexed_by_local(expr: &HirExpr, b_local: LocalId, target_var: VarId) -> bool {
    matches!(
        expr,
        HirExpr::FuncApp { func, args, .. }
            if args.len() == 1
                && matches!(&args[0], HirExpr::LocalVar { local, .. } if *local == b_local)
                && stutter_var(func) == Some(target_var)
    )
}

fn eval_dom_stutter_cmp_rt(
    op: BinOp,
    lhs: &HirExpr,
    rhs: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
    eq_lits: &mut Vec<StutterLit>,
) -> StutterConj {
    let same = is_var_indexed_by_local(lhs, b_local, target_var)
        && is_var_indexed_by_local(rhs, b_local, target_var);
    let lit = if is_var_indexed_by_local(lhs, b_local, target_var) {
        stutter_lit(rhs)
    } else if is_var_indexed_by_local(rhs, b_local, target_var) {
        stutter_lit(lhs)
    } else {
        None
    };
    match op {
        BinOp::Neq => {
            if same {
                return StutterConj::FalseErrorFree;
            }
            if let Some(l) = lit {
                return if eq_lits.contains(&l) {
                    StutterConj::FalseErrorFree
                } else {
                    StutterConj::BoolErrorFree
                };
            }
            StutterConj::Unknown
        }
        BinOp::Eq => {
            if same {
                return StutterConj::BoolErrorFree;
            }
            if let Some(l) = lit {
                if eq_lits.iter().any(|&el| el != l) {
                    return StutterConj::FalseErrorFree;
                }
                if !eq_lits.contains(&l) {
                    eq_lits.push(l);
                }
                return StutterConj::BoolErrorFree;
            }
            StutterConj::Unknown
        }
        _ => StutterConj::Unknown,
    }
}

fn eval_dom_stutter_conj_rt(
    expr: &HirExpr,
    b_local: LocalId,
    target_var: VarId,
    eq_lits: &mut Vec<StutterLit>,
) -> StutterConj {
    match expr {
        HirExpr::Bool(false) => StutterConj::FalseErrorFree,
        HirExpr::Bool(true) => StutterConj::BoolErrorFree,
        HirExpr::Not(inner, _) => {
            if let HirExpr::BinOp {
                op: BinOp::In,
                lhs,
                rhs,
                ..
            } = inner.as_ref()
                && matches!(lhs.as_ref(), HirExpr::LocalVar { local, .. } if *local == b_local)
                && domain_stutter_target_var(rhs) == Some(target_var)
            {
                return StutterConj::FalseErrorFree;
            }
            StutterConj::Unknown
        }
        HirExpr::BinOp {
            op: op @ (BinOp::In | BinOp::NotIn),
            lhs,
            rhs,
            ..
        } if matches!(lhs.as_ref(), HirExpr::LocalVar { local, .. } if *local == b_local) => {
            if domain_stutter_target_var(rhs) == Some(target_var) {
                return if *op == BinOp::In {
                    StutterConj::BoolErrorFree
                } else {
                    StutterConj::FalseErrorFree
                };
            }
            StutterConj::Unknown
        }
        HirExpr::BinOp {
            op: op @ (BinOp::Neq | BinOp::Eq),
            lhs,
            rhs,
            ..
        } => eval_dom_stutter_cmp_rt(*op, lhs, rhs, b_local, target_var, eq_lits),
        HirExpr::And(items, _) => {
            let mut all_bool = true;
            for it in items {
                match eval_dom_stutter_conj_rt(it, b_local, target_var, eq_lits) {
                    StutterConj::FalseErrorFree => return StutterConj::FalseErrorFree,
                    StutterConj::BoolErrorFree => {}
                    StutterConj::Unknown => {
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_bool {
                StutterConj::BoolErrorFree
            } else {
                StutterConj::Unknown
            }
        }
        HirExpr::Or(items, _) => {
            let mut all_false = true;
            let mut all_bool = true;
            for it in items {
                let mut branch_lits = eq_lits.clone();
                match eval_dom_stutter_conj_rt(it, b_local, target_var, &mut branch_lits) {
                    StutterConj::FalseErrorFree => {}
                    StutterConj::BoolErrorFree => all_false = false,
                    StutterConj::Unknown => {
                        all_false = false;
                        all_bool = false;
                        break;
                    }
                }
            }
            if all_false {
                StutterConj::FalseErrorFree
            } else if all_bool {
                StutterConj::BoolErrorFree
            } else {
                StutterConj::Unknown
            }
        }
        _ => StutterConj::Unknown,
    }
}

/// Computes a sound over-approximation `(unskippable, vars_mask)` of state variables that can
/// be evaluated when running `expr` on a stutter transition `(s, s)`.
///
/// If `expr(s, s)` evaluated to `Ok(true)` and a transition `s -> s'` leaves every variable
/// in `vars_mask` unchanged (`!unskippable`), `expr(s', s')` is guaranteed to return `Ok(true)`.
pub(crate) fn expr_action_stutter_dep_vars_mask(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
    op_all_read: &[(bool, u128)],
    expr: &HirExpr,
) -> (bool, u128) {
    expr_action_stutter_dep_vars_rec(spec, overrides, side_effects, op_all_read, expr, 0)
}

#[allow(clippy::too_many_lines)]
fn expr_action_stutter_dep_vars_rec(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
    op_all_read: &[(bool, u128)],
    expr: &HirExpr,
    depth: usize,
) -> (bool, u128) {
    let num_vars = spec.vars.len();
    if num_vars > 128 {
        return (true, 0);
    }
    match expr {
        HirExpr::StateVar { var, .. } => {
            if var.0 < 128 {
                return (false, 1u128 << u32::from(var.0));
            }
            return (true, 0);
        }
        HirExpr::Prime(inner, _) | HirExpr::Unchanged(inner, _) => {
            return expr_all_vars_in_prime_mask(
                overrides,
                side_effects,
                op_all_read,
                num_vars,
                inner,
            );
        }
        HirExpr::Builtin {
            op: BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert | BuiltinOp::RandomElement,
            ..
        }
        | HirExpr::Enabled(_, _)
        | HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => {
            return (true, 0);
        }
        HirExpr::Implies(lhs, rhs, _) => {
            let (lu, lm) = expr_action_stutter_dep_vars_rec(
                spec,
                overrides,
                side_effects,
                op_all_read,
                lhs,
                depth,
            );
            let mut eqs = Vec::new();
            if matches!(
                eval_stutter_conj(spec, overrides, lhs, &mut eqs, 0),
                StutterConj::FalseErrorFree
            ) {
                return (lu, lm);
            }
            let (ru, rm) = expr_action_stutter_dep_vars_rec(
                spec,
                overrides,
                side_effects,
                op_all_read,
                rhs,
                depth,
            );
            return (lu | ru, lm | rm);
        }
        HirExpr::Forall { binders, body, .. } | HirExpr::Exists { binders, body, .. } => {
            let is_forall = matches!(expr, HirExpr::Forall { .. });
            let mut unskippable = false;
            let mut mask = 0u128;
            for b in binders {
                let (bu, bm) = expr_action_stutter_dep_vars_rec(
                    spec,
                    overrides,
                    side_effects,
                    op_all_read,
                    &b.set,
                    depth,
                );
                unskippable |= bu;
                mask |= bm;
                if binders.len() == 1
                    && let Some(diff_v) = set_diff_stutters_empty(&b.set)
                {
                    if diff_v.0 >= 128 {
                        unskippable = true;
                    } else {
                        mask |= 1u128 << u32::from(diff_v.0);
                    }
                    return (unskippable, mask);
                }
            }
            if is_forall
                && binders.len() == 1
                && let BinderPattern::Single(b_local) = binders[0].pattern
                && let Some(target_var) = domain_stutter_target_var(&binders[0].set)
                && let HirExpr::Implies(ante, _cons, _) = body.as_ref()
            {
                let mut eq_lits = Vec::new();
                if matches!(
                    eval_dom_stutter_conj_rt(ante, b_local, target_var, &mut eq_lits),
                    StutterConj::FalseErrorFree
                ) {
                    if target_var.0 >= 128 {
                        unskippable = true;
                    } else {
                        mask |= 1u128 << u32::from(target_var.0);
                    }
                    return (unskippable, mask);
                }
            }
            let (cu, cm) = expr_action_stutter_dep_vars_rec(
                spec,
                overrides,
                side_effects,
                op_all_read,
                body,
                depth,
            );
            return (unskippable | cu, mask | cm);
        }
        HirExpr::OpCall { op, args, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            if side_effects[r] {
                return (true, 0);
            }
            let def = &spec.ops[r];
            if args.is_empty()
                && depth < 16
                && !def.is_recursive
                && let OpBody::Expr(inner) = &def.body
            {
                return expr_action_stutter_dep_vars_rec(
                    spec,
                    overrides,
                    side_effects,
                    op_all_read,
                    inner,
                    depth + 1,
                );
            }
            let (mut unskippable, mut mask) = op_all_read[r];
            for a in args {
                let (au, am) = expr_action_stutter_dep_vars_rec(
                    spec,
                    overrides,
                    side_effects,
                    op_all_read,
                    a,
                    depth,
                );
                unskippable |= au;
                mask |= am;
            }
            return (unskippable, mask);
        }
        HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            return if side_effects[r] {
                (true, 0)
            } else {
                op_all_read[r]
            };
        }
        _ => {}
    }
    let mut unskippable = false;
    let mut mask = 0u128;
    visit_hir_children(expr, &mut |child| {
        let (cu, cm) = expr_action_stutter_dep_vars_rec(
            spec,
            overrides,
            side_effects,
            op_all_read,
            child,
            depth,
        );
        unskippable |= cu;
        mask |= cm;
    });
    (unskippable, mask)
}

pub(crate) type OpVarMasks = Vec<(bool, u128)>;

/// Computes `(op_all_read, op_primed_read)` for action-property stuttering checks.
pub(crate) fn compute_op_action_primed_vars(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
) -> (OpVarMasks, OpVarMasks) {
    let op_all_read = compute_op_read_vars_inner(spec, overrides, side_effects, true);
    let num_vars = spec.vars.len();
    let too_many_vars = num_vars > 128;
    let mut op_primed_read: Vec<(bool, u128)> = vec![(too_many_vars, 0); spec.ops.len()];
    for _ in 0..=spec.ops.len() {
        let mut changed = false;
        for idx in 0..spec.ops.len() {
            let target = usize::from(overrides[idx].0);
            let (unskippable, mask) = if side_effects[idx] || too_many_vars {
                (true, 0)
            } else {
                match &spec.ops[target].body {
                    OpBody::Expr(expr) => expr_action_primed_vars_mask(
                        overrides,
                        side_effects,
                        &op_all_read,
                        &op_primed_read,
                        num_vars,
                        expr,
                    ),
                    OpBody::Constant(_) | OpBody::Extern(_) => (false, 0),
                }
            };
            if (unskippable, mask) != op_primed_read[idx] {
                op_primed_read[idx] = (unskippable, mask);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (op_all_read, op_primed_read)
}

pub(crate) fn expr_action_primed_vars_mask(
    overrides: &[OpId],
    side_effects: &[bool],
    op_all_read: &[(bool, u128)],
    op_primed_read: &[(bool, u128)],
    num_vars: usize,
    expr: &HirExpr,
) -> (bool, u128) {
    if num_vars > 128 {
        return (true, 0);
    }
    match expr {
        HirExpr::Prime(inner, _) | HirExpr::Unchanged(inner, _) => {
            return expr_all_vars_in_prime_mask(
                overrides,
                side_effects,
                op_all_read,
                num_vars,
                inner,
            );
        }
        HirExpr::Builtin {
            op: BuiltinOp::Print | BuiltinOp::PrintT | BuiltinOp::Assert | BuiltinOp::RandomElement,
            ..
        }
        | HirExpr::Enabled(_, _)
        | HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => {
            return (true, 0);
        }
        _ => {}
    }
    let mut unskippable = false;
    let mut mask = 0u128;
    match expr {
        HirExpr::OpCall { op, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            if side_effects[r] {
                unskippable = true;
            } else {
                let (u, m) = op_primed_read[r];
                unskippable |= u;
                mask |= m;
            }
        }
        HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let r = usize::from(overrides[usize::from(op.0)].0);
            if side_effects[r] {
                unskippable = true;
            } else {
                let (u, m) = op_all_read[r];
                unskippable |= u;
                mask |= m;
            }
        }
        _ => {}
    }
    visit_hir_children(expr, &mut |child| {
        let (cu, cm) = expr_action_primed_vars_mask(
            overrides,
            side_effects,
            op_all_read,
            op_primed_read,
            num_vars,
            child,
        );
        unskippable |= cu;
        mask |= cm;
    });
    (unskippable, mask)
}

/// Exact TLA+ floor division toward negative infinity:
/// `5 \div 2 = 2`, `(-1) \div 3 = -1`, `7 \div (-3) = -3`, `(-7) \div (-3) = 2`.
///
/// # Errors
///
/// Returns [`EvalErrorKind::DivisionByZero`] when `b == 0`, or
/// [`EvalErrorKind::EvalFailure`] on `i64::MIN \div -1` overflow.
pub fn floor_div(a: i64, b: i64, span: Span) -> EvalResult<i64> {
    if b == 0 {
        return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
    }
    let a128 = i128::from(a);
    let b128 = i128::from(b);
    let mut q = a128 / b128;
    let r = a128 % b128;
    if r != 0 && ((r < 0) != (b128 < 0)) {
        q -= 1;
    }
    i64::try_from(q).map_err(|_| {
        EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Integer overflow in \\div".to_owned(),
            },
            span,
        )
    })
}

/// Exact TLA+ modulus `a % b` matching TLC (`b > 0`, `a = b * (a \div b) + (a % b)`).
///
/// # Errors
///
/// Returns [`EvalErrorKind::DivisionByZero`] when `b == 0`, or
/// [`EvalErrorKind::EvalFailure`] when `b < 0`.
pub fn tla_mod(a: i64, b: i64, span: Span) -> EvalResult<i64> {
    if b == 0 {
        return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
    }
    if b < 0 {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Second argument of % must be positive".to_owned(),
            },
            span,
        ));
    }
    Ok(a.rem_euclid(b))
}

fn disable_lazy_binding<'a>(binding: &LocalBinding<'a>) -> LocalBinding<'a> {
    match binding {
        LocalBinding::Val(v) => LocalBinding::Val(v.clone()),
        LocalBinding::Call(Callable::OpRef(op)) => LocalBinding::Call(Callable::OpRef(*op)),
        LocalBinding::Call(Callable::Lambda {
            params,
            body,
            captured,
        }) => LocalBinding::Call(Callable::Lambda {
            params,
            body,
            captured: disable_lazy_memo_locals(captured),
        }),
        LocalBinding::Call(Callable::LocalOp {
            def,
            siblings,
            captured,
            shared_memos: _,
            shared_active,
        }) => LocalBinding::Call(Callable::LocalOp {
            def,
            siblings,
            captured: disable_lazy_memo_locals(captured),
            shared_memos: None,
            shared_active: shared_active.clone(),
        }),
        LocalBinding::Lazy(thunk) => LocalBinding::Lazy(Rc::new(LazyThunk {
            expr: thunk.expr,
            captured: disable_lazy_memo_locals(&thunk.captured),
            siblings: thunk.siblings,
            shared_memos: None,
            active_slot: thunk.active_slot.clone(),
            in_prime: false,
            memoize: false,
            cached: Rc::new(RefCell::new(None)),
        })),
    }
}

fn disable_lazy_memo_locals<'a>(
    locals: &[(LocalId, LocalBinding<'a>)],
) -> Vec<(LocalId, LocalBinding<'a>)> {
    locals
        .iter()
        .map(|(id, b)| (*id, disable_lazy_binding(b)))
        .collect()
}

type SharedMemos = Rc<[Rc<RefCell<Option<Value>>>]>;
type SharedActive = Rc<[Cell<bool>]>;

struct ThunkActiveGuard<'a>(&'a Cell<bool>);

impl Drop for ThunkActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

struct PauseActiveGuard<'a>(&'a Cell<bool>);

impl Drop for PauseActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

#[derive(Clone)]
enum Callable<'a> {
    OpRef(OpId),
    Lambda {
        params: &'a [LocalId],
        body: &'a HirExpr,
        captured: Vec<(LocalId, LocalBinding<'a>)>,
    },
    LocalOp {
        def: &'a LocalOpDef,
        siblings: &'a [LocalOpDef],
        captured: Vec<(LocalId, LocalBinding<'a>)>,
        shared_memos: Option<SharedMemos>,
        shared_active: Option<SharedActive>,
    },
}

#[derive(Clone)]
struct LazyThunk<'a> {
    expr: &'a HirExpr,
    captured: Vec<(LocalId, LocalBinding<'a>)>,
    siblings: &'a [LocalOpDef],
    shared_memos: Option<SharedMemos>,
    active_slot: Option<(SharedActive, usize)>,
    in_prime: bool,
    memoize: bool,
    cached: Rc<RefCell<Option<Value>>>,
}

#[derive(Clone)]
enum LocalBinding<'a> {
    Val(Value),
    Call(Callable<'a>),
    Lazy(Rc<LazyThunk<'a>>),
}

enum StateView<'a> {
    Complete {
        cur: &'a [Value],
        next: Option<&'a [Option<Value>]>,
    },
    PartialInit(&'a [Option<Value>]),
}

impl StateView<'_> {
    fn read_var(
        &self,
        spec: &CompiledSpec,
        var: VarId,
        in_prime: bool,
        span: Span,
    ) -> EvalResult<Value> {
        let idx = usize::from(var.0);
        let var_name = || {
            spec.vars
                .get(idx)
                .map_or_else(|| format!("var#{idx}"), |v| v.name.clone())
        };
        match self {
            Self::Complete { cur, next } => {
                if in_prime {
                    let Some(ns) = next else {
                        return Err(EvalError::new(
                            EvalErrorKind::UnboundVar { var: var_name() },
                            span,
                        ));
                    };
                    let Some(Some(val)) = ns.get(idx) else {
                        return Err(EvalError::new(
                            EvalErrorKind::UnboundVar { var: var_name() },
                            span,
                        ));
                    };
                    Ok(val.clone())
                } else {
                    let Some(val) = cur.get(idx) else {
                        return Err(EvalError::new(
                            EvalErrorKind::UnboundVar { var: var_name() },
                            span,
                        ));
                    };
                    Ok(val.clone())
                }
            }
            Self::PartialInit(slots) => {
                if in_prime {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Primed variable referenced during Init evaluation".to_owned(),
                        },
                        span,
                    ));
                }
                let Some(Some(val)) = slots.get(idx) else {
                    return Err(EvalError::new(
                        EvalErrorKind::UnboundVar { var: var_name() },
                        span,
                    ));
                };
                Ok(val.clone())
            }
        }
    }
}

/// Complete HIR interpreter evaluator implementing [`eistla_ir::SpecEvaluator`].
#[derive(Clone, Debug)]
pub struct HirEvaluator {
    spec: Arc<CompiledSpec>,
}

impl HirEvaluator {
    /// Creates an [`HirEvaluator`] for `spec`.
    #[must_use]
    pub const fn new(spec: Arc<CompiledSpec>) -> Self {
        Self { spec }
    }

    fn callable_arity(&self, ctx: &dyn EvalContext, callable: &Callable<'_>) -> usize {
        match callable {
            Callable::OpRef(op) => self.spec.op(ctx.resolve_op(*op)).params.len(),
            Callable::Lambda { params, .. } => params.len(),
            Callable::LocalOp { def, .. } => def.params.len(),
        }
    }

    /// Evaluates a constant-level [`HirExpr`] with empty state.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or references state variables.
    pub fn eval_const_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Value> {
        let mut locals = Vec::new();
        let view = StateView::Complete {
            cur: &[],
            next: None,
        };
        self.eval_expr_inner(ctx, expr, &view, false, &mut locals, 0)
    }

    /// Generates all initial states satisfying an arbitrary `Init` HIR expression
    /// (for example decomposed from `SPECIFICATION`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or leaves a variable unbound.
    pub fn generate_init_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
    ) -> EvalResult<Vec<State>> {
        let mut solver = ActionSolver {
            eval: self,
            ctx,
            is_init: true,
            unprimed: &[],
            partial: PartialState::new(self.spec.vars.len()),
            trail: Vec::new(),
            locals: Vec::new(),
            cur_action: None,
            depth: 0,
        };
        let mut out = Vec::new();
        let var_names: Vec<String> = self.spec.vars.iter().map(|v| v.name.clone()).collect();
        let default_span = expr.span().unwrap_or_default();
        solver.solve_expr(expr, &mut |s| {
            let state = s.partial.clone().into_state(&var_names, default_span)?;
            out.push(state);
            Ok(true)
        })?;
        Ok(out)
    }

    /// Generates all successor transitions satisfying an arbitrary `Next` HIR
    /// expression (for example decomposed from `SPECIFICATION`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    pub fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        let mut solver = ActionSolver {
            eval: self,
            ctx,
            is_init: false,
            unprimed: &state.0,
            partial: PartialState::new(self.spec.vars.len()),
            trail: Vec::new(),
            locals: Vec::new(),
            cur_action: None,
            depth: 0,
        };
        let mut out = Vec::new();
        let var_names: Vec<String> = self.spec.vars.iter().map(|v| v.name.clone()).collect();
        let default_span = expr.span().unwrap_or_default();
        solver.solve_expr(expr, &mut |s| {
            let next_state = s.partial.clone().into_state(&var_names, default_span)?;
            let (action_name, span) = match &s.cur_action {
                Some((name, sp)) => (Some(name.clone()), Some(*sp)),
                None => (None, expr.span()),
            };
            out.push(Transition {
                action_name,
                span,
                state: next_state,
            });
            Ok(true)
        })?;
        Ok(out)
    }

    /// Decomposes `expr` into independent top-level action disjuncts (matching
    /// TLC's `Tool.getActionsAppl`: 0-ary `OpCall`s and `Or`, capped at
    /// `MAX_ACTION_DISJUNCTS`) so simulation mirrors TLC's uniform disjunct
    /// selection while keeping atomic actions and top-level conjunctions intact.
    /// Returns `None` when `expr` does not split into multiple disjuncts.
    #[must_use]
    pub fn decompose_next_disjuncts(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
    ) -> Option<Vec<HirExpr>> {
        let branches = collect_action_disjuncts(self.spec.as_ref(), ctx, expr, 0);
        if branches.len() > 1 {
            Some(branches)
        } else {
            None
        }
    }

    /// Evaluates precomputed action disjuncts and returns non-empty per-disjunct
    /// transition groups.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if transition generation fails.
    pub fn generate_next_from_disjuncts(
        &self,
        ctx: &dyn EvalContext,
        disjuncts: &[HirExpr],
        state: &State,
    ) -> EvalResult<Vec<Vec<Transition>>> {
        let mut groups = Vec::with_capacity(disjuncts.len());
        for branch in disjuncts {
            let trs = self.generate_next_expr(ctx, branch, state)?;
            if !trs.is_empty() {
                groups.push(trs);
            }
        }
        Ok(groups)
    }

    /// Generates transitions grouped by decomposed action disjuncts when `expr`
    /// splits into multiple disjuncts, returning `(true, groups)`. Otherwise
    /// returns `(false, vec![all_transitions])`.
    ///
    /// Used by simulation to mirror TLC's uniform action-disjunct choice.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if transition generation fails.
    pub fn generate_next_disjuncts(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<(bool, Vec<Vec<Transition>>)> {
        if let Some(branches) = self.decompose_next_disjuncts(ctx, expr) {
            let groups = self.generate_next_from_disjuncts(ctx, &branches, state)?;
            return Ok((true, groups));
        }
        let all = self.generate_next_expr(ctx, expr, state)?;
        if all.is_empty() {
            Ok((false, Vec::new()))
        } else {
            Ok((false, vec![all]))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_op_with_bindings<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        op: OpId,
        view: &StateView<'_>,
        in_prime: bool,
        args: &[LocalBinding<'a>],
        call_span: Span,
        depth: usize,
    ) -> EvalResult<Value> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Maximum operator recursion depth exceeded".to_owned(),
                },
                call_span,
            ));
        }
        let resolved = ctx.resolve_op(op);
        let op_def = self.spec.op(resolved);
        if args.len() != op_def.params.len() {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: format!(
                        "Operator `{}` expected {} arguments, got {}",
                        op_def.name,
                        op_def.params.len(),
                        args.len()
                    ),
                },
                call_span,
            ));
        }

        match &op_def.body {
            OpBody::Constant(cid) => {
                if !op_def.params.is_empty() {
                    return Err(EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!(
                                "Higher-order constant `{}` must be overridden with `<-`",
                                op_def.name
                            ),
                        },
                        call_span,
                    ));
                }
                ctx.const_value(*cid).cloned().ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!("Constant `{}` is not assigned a value", op_def.name),
                        },
                        call_span,
                    )
                })
            }
            OpBody::Extern(eid) => ctx.extern_value(*eid).cloned().ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: format!("Extern symbol `{}` is not bound", op_def.name),
                    },
                    call_span,
                )
            }),
            OpBody::Expr(body) => {
                if args.is_empty()
                    && !op_def.is_recursive
                    && op_def.level == OpLevel::Constant
                    && let Some(cached) = ctx.cached_const_op(resolved)
                {
                    return Ok(cached.clone());
                }
                let mut locals = Vec::with_capacity(op_def.params.len());
                for (param, arg) in op_def.params.iter().zip(args.iter()) {
                    locals.push((param.local, arg.clone()));
                }
                self.eval_expr_inner(ctx, body, view, in_prime, &mut locals, depth + 1)
                    .map_err(|err| err.with_frame(op_def.name.clone(), call_span))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_expr_inner<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        expr: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        depth: usize,
    ) -> EvalResult<Value> {
        match expr {
            HirExpr::Bool(b) => Ok(Value::Bool(*b)),
            HirExpr::Int(n) => Ok(Value::Int(*n)),
            HirExpr::Str(s) => Ok(Value::Str(*s)),
            HirExpr::BuiltinSet(b) => Ok(Value::LazySet(Arc::new(LazySet::Builtin(*b)))),
            HirExpr::StateVar { var, span } => view.read_var(&self.spec, *var, in_prime, *span),
            HirExpr::LocalVar { local, span } => match find_local(locals, *local).cloned() {
                Some(LocalBinding::Val(v)) => Ok(v),
                Some(LocalBinding::Lazy(thunk)) => {
                    let eff_in_prime = thunk.in_prime || in_prime;
                    let can_memo = thunk.memoize && !eff_in_prime;
                    if can_memo && let Some(cached) = thunk.cached.borrow().as_ref() {
                        return Ok(cached.clone());
                    }
                    if depth > MAX_RECURSION_DEPTH {
                        return Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Maximum local evaluation recursion depth exceeded"
                                    .to_owned(),
                            },
                            *span,
                        ));
                    }
                    let _active_guard = if let Some((ref act, idx)) = thunk.active_slot {
                        if act[idx].get() {
                            return Err(EvalError::new(
                                EvalErrorKind::EvalFailure {
                                    message: "Maximum local evaluation recursion depth exceeded"
                                        .to_owned(),
                                },
                                *span,
                            ));
                        }
                        act[idx].set(true);
                        Some(ThunkActiveGuard(&act[idx]))
                    } else {
                        None
                    };
                    let mut sub_locals = thunk.captured.clone();
                    if !thunk.siblings.is_empty() {
                        let memo_arg = if can_memo {
                            thunk.shared_memos.as_ref()
                        } else {
                            None
                        };
                        Self::push_recursive_siblings(
                            thunk.siblings,
                            &thunk.captured,
                            eff_in_prime,
                            can_memo,
                            memo_arg,
                            thunk.active_slot.as_ref().map(|(a, _)| a),
                            &mut sub_locals,
                        );
                    }
                    let val = self.eval_expr_inner(
                        ctx,
                        thunk.expr,
                        view,
                        eff_in_prime,
                        &mut sub_locals,
                        depth + 1,
                    )?;
                    if can_memo {
                        *thunk.cached.borrow_mut() = Some(val.clone());
                    }
                    Ok(val)
                }
                Some(LocalBinding::Call(_)) => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Higher-order operator parameter used as a value".to_owned(),
                    },
                    *span,
                )),
                None => Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: format!("Unbound local variable {local:?}"),
                    },
                    *span,
                )),
            },
            HirExpr::Const { cid, op, span } => {
                let resolved = ctx.resolve_op(*op);
                if resolved != *op {
                    return self.eval_op_with_bindings(
                        ctx,
                        resolved,
                        view,
                        in_prime,
                        &[],
                        *span,
                        depth + 1,
                    );
                }
                ctx.const_value(*cid).cloned().ok_or_else(|| {
                    let name = self.spec.op(*op).name.clone();
                    EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: format!("Constant `{name}` is not assigned a value"),
                        },
                        *span,
                    )
                })
            }
            HirExpr::OpCall { op, args, span } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for arg in args {
                    eval_args.push(self.eval_arg(ctx, arg, view, in_prime, locals, depth)?);
                }
                self.eval_op_with_bindings(ctx, *op, view, in_prime, &eval_args, *span, depth)
            }
            HirExpr::OpRef { span, .. } | HirExpr::Lambda { span, .. } => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Operator reference or LAMBDA cannot be evaluated as a plain value"
                        .to_owned(),
                },
                *span,
            )),
            HirExpr::LocalCall { local, args, span } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for arg in args {
                    eval_args.push(self.eval_arg(ctx, arg, view, in_prime, locals, depth)?);
                }
                let Some(LocalBinding::Call(callable)) = find_local(locals, *local).cloned() else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Local call target is not an operator".to_owned(),
                        },
                        *span,
                    ));
                };
                self.invoke_callable(ctx, callable, &eval_args, view, in_prime, *span, depth)
            }
            HirExpr::Not(inner, span) => {
                let b = self.eval_bool(ctx, inner, view, in_prime, locals, *span, depth)?;
                Ok(Value::Bool(!b))
            }
            HirExpr::And(items, span) => {
                for item in items {
                    if !self.eval_bool(ctx, item, view, in_prime, locals, *span, depth)? {
                        return Ok(Value::Bool(false));
                    }
                }
                Ok(Value::Bool(true))
            }
            HirExpr::Or(items, span) => {
                for item in items {
                    if self.eval_bool(ctx, item, view, in_prime, locals, *span, depth)? {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            HirExpr::Implies(lhs, rhs, span) => {
                if !self.eval_bool(ctx, lhs, view, in_prime, locals, *span, depth)? {
                    return Ok(Value::Bool(true));
                }
                let r = self.eval_bool(ctx, rhs, view, in_prime, locals, *span, depth)?;
                Ok(Value::Bool(r))
            }
            HirExpr::Iff(lhs, rhs, span) => {
                let l = self.eval_bool(ctx, lhs, view, in_prime, locals, *span, depth)?;
                let r = self.eval_bool(ctx, rhs, view, in_prime, locals, *span, depth)?;
                Ok(Value::Bool(l == r))
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                if self.eval_bool(ctx, cond, view, in_prime, locals, *span, depth)? {
                    self.eval_expr_inner(ctx, then_br, view, in_prime, locals, depth)
                } else {
                    self.eval_expr_inner(ctx, else_br, view, in_prime, locals, depth)
                }
            }
            HirExpr::Case { arms, other, span } => {
                for (cond, body) in arms {
                    if self.eval_bool(ctx, cond, view, in_prime, locals, *span, depth)? {
                        return self.eval_expr_inner(ctx, body, view, in_prime, locals, depth);
                    }
                }
                if let Some(other_expr) = other {
                    self.eval_expr_inner(ctx, other_expr, view, in_prime, locals, depth)
                } else {
                    Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "CASE expression had no matching arm and no OTHER".to_owned(),
                        },
                        *span,
                    ))
                }
            }
            HirExpr::Let { defs, body, .. } => {
                let saved = locals.len();
                let mut i = 0usize;
                while i < defs.len() {
                    let self_or_forward_ref =
                        defs[i..].iter().any(|d| defs[i].body.uses_local(d.local));
                    if defs[i].params.is_empty() && !self_or_forward_ref {
                        Self::push_local_def(&defs[i], in_prime, locals);
                        i += 1;
                    } else {
                        let end = LocalOpDef::mutual_group_end(defs, i);
                        if end - i >= 2 || (end - i == 1 && defs[i].params.is_empty()) {
                            let base = locals.clone();
                            let sibs = &defs[i..end];
                            Self::push_recursive_siblings(
                                sibs, &base, in_prime, !in_prime, None, None, locals,
                            );
                        } else {
                            Self::push_local_def(&defs[i], in_prime, locals);
                        }
                        i = end;
                    }
                }
                let res = self.eval_expr_inner(ctx, body, view, in_prime, locals, depth);
                locals.truncate(saved);
                res
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => {
                let res =
                    self.eval_forall(ctx, binders, 0, body, view, in_prime, locals, *span, depth)?;
                Ok(Value::Bool(res))
            }
            HirExpr::Exists {
                binders,
                body,
                span,
            } => {
                let res =
                    self.eval_exists(ctx, binders, 0, body, view, in_prime, locals, *span, depth)?;
                Ok(Value::Bool(res))
            }
            HirExpr::Choose { binder, body, span } => {
                self.eval_choose(ctx, binder, body, view, in_prime, locals, *span, depth)
            }
            HirExpr::UnaryOp {
                op: UnaryOp::Neg,
                expr: inner,
                span,
            } => {
                let n = self.eval_int(ctx, inner, view, in_prime, locals, *span, depth)?;
                n.checked_neg().map(Value::Int).ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Integer overflow in unary negation".to_owned(),
                        },
                        *span,
                    )
                })
            }
            HirExpr::BinOp { op, lhs, rhs, span } => {
                self.eval_binop(ctx, *op, lhs, rhs, view, in_prime, locals, *span, depth)
            }
            HirExpr::SetEnum(items, span) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_expr_inner(ctx, item, view, in_prime, locals, depth)?);
                }
                Value::make_set(out, *span)
            }
            HirExpr::SetFilter { binder, pred, span } => {
                let set_val =
                    self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
                let elems = set_val.enumerate_at(*span)?;
                let mut out = Vec::new();
                for elem in elems {
                    let saved = locals.len();
                    let keep = (|| {
                        bind_pattern(locals, &binder.pattern, &elem, *span)?;
                        self.eval_bool(ctx, pred, view, in_prime, locals, *span, depth)
                    })();
                    locals.truncate(saved);
                    if keep? {
                        out.push(elem);
                    }
                }
                Value::make_set(out, *span)
            }
            HirExpr::SetMap {
                expr: map_expr,
                binders,
                span,
            } => {
                let mut out = Vec::new();
                self.eval_set_map(
                    ctx, map_expr, binders, 0, view, in_prime, locals, depth, &mut out,
                )?;
                Value::make_set(out, *span)
            }
            HirExpr::Subset(inner, span) => {
                let s = self.eval_expr_inner(ctx, inner, view, in_prime, locals, depth)?;
                s.ensure_is_set(*span)?;
                Ok(Value::make_subset(s))
            }
            HirExpr::BigUnion(inner, span) => {
                let outer = self.eval_expr_inner(ctx, inner, view, in_prime, locals, depth)?;
                let parts = outer.enumerate_at(*span)?;
                let mut any_infinite = false;
                for p in &parts {
                    p.ensure_is_set(*span)?;
                    if !p.is_finite() {
                        any_infinite = true;
                    }
                }
                if any_infinite {
                    return Ok(Value::LazySet(Arc::new(LazySet::Union(Arc::from(parts)))));
                }
                let mut items = Vec::new();
                for p in parts {
                    items.extend(p.enumerate_at(*span)?);
                }
                Value::make_set(items, *span)
            }
            HirExpr::Cross(sets, span) => {
                let mut vals = Vec::with_capacity(sets.len());
                for s in sets {
                    vals.push(self.eval_expr_inner(ctx, s, view, in_prime, locals, depth)?);
                }
                Value::cross(vals, *span)
            }
            HirExpr::FuncCtor {
                binders,
                body,
                span,
            } => {
                let mut pairs = Vec::new();
                let mut keys_buf = Vec::with_capacity(binders.len());
                self.eval_func_ctor(
                    ctx,
                    binders,
                    0,
                    body,
                    view,
                    in_prime,
                    locals,
                    depth,
                    &mut keys_buf,
                    &mut pairs,
                )?;
                Value::make_func(pairs, *span)
            }
            HirExpr::FuncSet {
                domain,
                codomain,
                span,
            } => {
                let dom = self.eval_expr_inner(ctx, domain, view, in_prime, locals, depth)?;
                let cod = self.eval_expr_inner(ctx, codomain, view, in_prime, locals, depth)?;
                dom.ensure_is_set(*span)?;
                cod.ensure_is_set(*span)?;
                Ok(Value::make_func_set(dom, cod))
            }
            HirExpr::FuncApp { func, args, span } => {
                let f = self.eval_expr_inner(ctx, func, view, in_prime, locals, depth)?;
                let key = if args.len() == 1 {
                    self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?
                } else {
                    let mut ks = Vec::with_capacity(args.len());
                    for a in args {
                        ks.push(self.eval_expr_inner(ctx, a, view, in_prime, locals, depth)?);
                    }
                    Value::Seq(Arc::from(ks))
                };
                f.apply(&key, *span)
            }
            HirExpr::Domain(inner, span) => {
                let f = self.eval_expr_inner(ctx, inner, view, in_prime, locals, depth)?;
                f.domain(*span)
            }
            HirExpr::RecordCtor(fields, _) => {
                let mut pairs = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    pairs.push((
                        *k,
                        self.eval_expr_inner(ctx, v, view, in_prime, locals, depth)?,
                    ));
                }
                Ok(Value::make_record(pairs))
            }
            HirExpr::RecordSet(fields, span) => {
                let mut pairs = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let set_val = self.eval_expr_inner(ctx, v, view, in_prime, locals, depth)?;
                    set_val.ensure_is_set(*span)?;
                    pairs.push((*k, set_val));
                }
                Ok(Value::make_record_set(pairs))
            }
            HirExpr::FieldAccess {
                record,
                field,
                span,
            } => {
                let rec = self.eval_expr_inner(ctx, record, view, in_prime, locals, depth)?;
                rec.field(*field, *span)
            }
            HirExpr::Except { base, updates, .. } => {
                let mut cur = self.eval_expr_inner(ctx, base, view, in_prime, locals, depth)?;
                for upd in updates {
                    let mut path = Vec::with_capacity(upd.path.len());
                    for step in &upd.path {
                        match step {
                            ExceptStep::Field(fid) => path.push(ExceptPathKey::Field(*fid)),
                            ExceptStep::Index(exprs) => {
                                let mut vals = Vec::with_capacity(exprs.len());
                                for e in exprs {
                                    vals.push(
                                        self.eval_expr_inner(
                                            ctx, e, view, in_prime, locals, depth,
                                        )?,
                                    );
                                }
                                path.push(ExceptPathKey::Index(vals));
                            }
                        }
                    }
                    cur = cur.except_at(
                        &path,
                        |old_val| {
                            let saved = locals.len();
                            locals.push((upd.at_local, LocalBinding::Val(old_val.clone())));
                            let res = self
                                .eval_expr_inner(ctx, &upd.value, view, in_prime, locals, depth);
                            locals.truncate(saved);
                            res
                        },
                        upd.span,
                    )?;
                }
                Ok(cur)
            }
            HirExpr::Tuple(items, _) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_expr_inner(ctx, item, view, in_prime, locals, depth)?);
                }
                Ok(Value::Seq(Arc::from(out)))
            }
            HirExpr::Prime(inner, span) => {
                if in_prime {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Nested prime (`''`) is invalid".to_owned(),
                        },
                        *span,
                    ));
                }
                self.eval_expr_inner(ctx, inner, view, true, locals, depth)
            }
            HirExpr::Unchanged(inner, span) => {
                if in_prime {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Nested prime (`''`) is invalid".to_owned(),
                        },
                        *span,
                    ));
                }
                let cur_val = self.eval_expr_inner(ctx, inner, view, false, locals, depth)?;
                let nxt_val = self.eval_expr_inner(ctx, inner, view, true, locals, depth)?;
                Ok(Value::Bool(cur_val.tla_eq(&nxt_val, *span)?))
            }
            HirExpr::Enabled(inner, span) => {
                let cur_slice: Vec<Value> = match view {
                    StateView::Complete { cur, next } => {
                        if in_prime {
                            let Some(ns) = next else {
                                return Err(EvalError::new(
                                    EvalErrorKind::EvalFailure {
                                        message: "Missing primed state for ENABLED".to_owned(),
                                    },
                                    *span,
                                ));
                            };
                            let mut out = Vec::with_capacity(ns.len());
                            for (idx, slot) in ns.iter().enumerate() {
                                let Some(v) = slot else {
                                    return Err(EvalError::new(
                                        EvalErrorKind::UnboundVar {
                                            var: self.spec.vars[idx].name.clone(),
                                        },
                                        *span,
                                    ));
                                };
                                out.push(v.clone());
                            }
                            out
                        } else {
                            cur.to_vec()
                        }
                    }
                    StateView::PartialInit(slots) => {
                        let mut out = Vec::with_capacity(slots.len());
                        for (idx, slot) in slots.iter().enumerate() {
                            let Some(v) = slot else {
                                return Err(EvalError::new(
                                    EvalErrorKind::UnboundVar {
                                        var: self.spec.vars[idx].name.clone(),
                                    },
                                    *span,
                                ));
                            };
                            out.push(v.clone());
                        }
                        out
                    }
                };
                let mut solver = ActionSolver {
                    eval: self,
                    ctx,
                    is_init: false,
                    unprimed: &cur_slice,
                    partial: PartialState::new(self.spec.vars.len()),
                    trail: Vec::new(),
                    locals: disable_lazy_memo_locals(locals),
                    cur_action: None,
                    depth,
                };
                let mut found = false;
                let _ = solver.solve_expr(inner, &mut |_| {
                    found = true;
                    Ok(false)
                })?;
                Ok(Value::Bool(found))
            }
            HirExpr::Builtin { op, args, span } => {
                self.eval_builtin(ctx, *op, args, view, in_prime, locals, *span, depth)
            }
            HirExpr::Always(_, span)
            | HirExpr::Eventually(_, span)
            | HirExpr::LeadsTo(_, _, span)
            | HirExpr::BoxAction { span, .. }
            | HirExpr::WeakFairness { span, .. }
            | HirExpr::StrongFairness { span, .. } => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Temporal operator cannot be evaluated at state level".to_owned(),
                },
                *span,
            )),
        }
    }

    fn expr_can_memo_lazy_arg(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> bool {
        match expr {
            HirExpr::Prime(_, _)
            | HirExpr::Unchanged(_, _)
            | HirExpr::Enabled(_, _)
            | HirExpr::LocalCall { .. } => false,
            HirExpr::Const { op, .. } => {
                ctx.resolve_op(*op) == *op || ctx.op_is_state_or_const(&self.spec, *op)
            }
            HirExpr::OpCall { op, args, .. } => {
                ctx.op_is_state_or_const(&self.spec, *op)
                    && args.iter().all(|a| self.expr_can_memo_lazy_arg(ctx, a))
            }
            _ => {
                let mut ok = true;
                visit_hir_children(expr, &mut |child| {
                    if ok && !self.expr_can_memo_lazy_arg(ctx, child) {
                        ok = false;
                    }
                });
                ok
            }
        }
    }

    fn eval_arg<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        expr: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        depth: usize,
    ) -> EvalResult<LocalBinding<'a>> {
        match expr {
            HirExpr::OpRef { op, .. } => {
                Ok(LocalBinding::Call(Callable::OpRef(ctx.resolve_op(*op))))
            }
            HirExpr::Lambda { params, body, .. } => Ok(LocalBinding::Call(Callable::Lambda {
                params,
                body,
                captured: locals.clone(),
            })),
            HirExpr::LocalVar { local, span } => {
                find_local(locals, *local).cloned().ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: format!("Unbound local variable {local:?}"),
                        },
                        *span,
                    )
                })
            }
            HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) | HirExpr::BuiltinSet(_) => Ok(
                LocalBinding::Val(self.eval_expr_inner(ctx, expr, view, in_prime, locals, depth)?),
            ),
            HirExpr::StateVar { .. } => {
                let memoize = !in_prime
                    && matches!(view, StateView::Complete { cur, .. } if cur.len() == self.spec.vars.len());
                Ok(LocalBinding::Lazy(Rc::new(LazyThunk {
                    expr,
                    captured: locals.clone(),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    cached: Rc::new(RefCell::new(None)),
                })))
            }
            HirExpr::Const { cid, op, .. } => {
                if ctx.resolve_op(*op) == *op
                    && let Some(val) = ctx.const_value(*cid)
                {
                    return Ok(LocalBinding::Val(val.clone()));
                }
                let memoize = !in_prime
                    && matches!(view, StateView::Complete { cur, .. } if cur.len() == self.spec.vars.len())
                    && self.expr_can_memo_lazy_arg(ctx, expr);
                Ok(LocalBinding::Lazy(Rc::new(LazyThunk {
                    expr,
                    captured: locals.clone(),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    cached: Rc::new(RefCell::new(None)),
                })))
            }
            _ => {
                let memoize = !in_prime
                    && matches!(view, StateView::Complete { cur, .. } if cur.len() == self.spec.vars.len())
                    && !locals
                        .iter()
                        .any(|(_, b)| matches!(b, LocalBinding::Lazy(t) if !t.memoize))
                    && self.expr_can_memo_lazy_arg(ctx, expr);
                Ok(LocalBinding::Lazy(Rc::new(LazyThunk {
                    expr,
                    captured: locals.clone(),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize,
                    cached: Rc::new(RefCell::new(None)),
                })))
            }
        }
    }

    fn push_local_def<'a>(
        def: &'a LocalOpDef,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
    ) {
        if def.params.is_empty() {
            locals.push((
                def.local,
                LocalBinding::Lazy(Rc::new(LazyThunk {
                    expr: &def.body,
                    captured: locals.clone(),
                    siblings: &[],
                    shared_memos: None,
                    active_slot: None,
                    in_prime,
                    memoize: !in_prime,
                    cached: Rc::new(RefCell::new(None)),
                })),
            ));
        } else {
            let captured = locals.clone();
            locals.push((
                def.local,
                LocalBinding::Call(Callable::LocalOp {
                    def,
                    siblings: &[],
                    captured,
                    shared_memos: None,
                    shared_active: None,
                }),
            ));
        }
    }

    fn push_recursive_siblings<'a>(
        siblings: &'a [LocalOpDef],
        base_captured: &[(LocalId, LocalBinding<'a>)],
        in_prime: bool,
        memoize: bool,
        existing_memos: Option<&SharedMemos>,
        existing_active: Option<&SharedActive>,
        out: &mut Vec<(LocalId, LocalBinding<'a>)>,
    ) {
        let memos: SharedMemos = if let Some(m) = existing_memos {
            Rc::clone(m)
        } else {
            (0..siblings.len())
                .map(|_| Rc::new(RefCell::new(None)))
                .collect::<Vec<_>>()
                .into()
        };
        let active: SharedActive = if let Some(a) = existing_active {
            Rc::clone(a)
        } else {
            vec![Cell::new(false); siblings.len()].into()
        };
        for sib in siblings {
            if !sib.params.is_empty() {
                out.push((
                    sib.local,
                    LocalBinding::Call(Callable::LocalOp {
                        def: sib,
                        siblings,
                        captured: base_captured.to_vec(),
                        shared_memos: Some(Rc::clone(&memos)),
                        shared_active: Some(Rc::clone(&active)),
                    }),
                ));
            }
        }
        for (idx, sib) in siblings.iter().enumerate() {
            if sib.params.is_empty() {
                out.push((
                    sib.local,
                    LocalBinding::Lazy(Rc::new(LazyThunk {
                        expr: &sib.body,
                        captured: base_captured.to_vec(),
                        siblings,
                        shared_memos: Some(Rc::clone(&memos)),
                        active_slot: Some((Rc::clone(&active), idx)),
                        in_prime,
                        memoize,
                        cached: Rc::clone(&memos[idx]),
                    })),
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_callable<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        callable: Callable<'a>,
        args: &[LocalBinding<'a>],
        view: &StateView<'_>,
        in_prime: bool,
        span: Span,
        depth: usize,
    ) -> EvalResult<Value> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Maximum recursion depth exceeded".to_owned(),
                },
                span,
            ));
        }
        match callable {
            Callable::OpRef(op) => {
                self.eval_op_with_bindings(ctx, op, view, in_prime, args, span, depth)
            }
            Callable::Lambda {
                params,
                body,
                captured,
            } => {
                if params.len() != args.len() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: format!(
                                "LAMBDA expected {} arguments, got {}",
                                params.len(),
                                args.len()
                            ),
                        },
                        span,
                    ));
                }
                let mut child_locals = captured;
                for (pid, arg) in params.iter().zip(args.iter()) {
                    child_locals.push((*pid, arg.clone()));
                }
                self.eval_expr_inner(ctx, body, view, in_prime, &mut child_locals, depth + 1)
            }
            Callable::LocalOp {
                def,
                siblings,
                captured,
                shared_memos,
                shared_active,
            } => {
                if def.params.len() != args.len() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: format!(
                                "Local operator `{}` expected {} arguments, got {}",
                                def.name,
                                def.params.len(),
                                args.len()
                            ),
                        },
                        span,
                    ));
                }
                let mut child_locals = captured;
                if siblings.is_empty() {
                    child_locals.push((
                        def.local,
                        LocalBinding::Call(Callable::LocalOp {
                            def,
                            siblings: &[],
                            captured: child_locals.clone(),
                            shared_memos: None,
                            shared_active: None,
                        }),
                    ));
                } else {
                    let base = child_locals.clone();
                    let memo_arg = if in_prime {
                        None
                    } else {
                        shared_memos.as_ref()
                    };
                    Self::push_recursive_siblings(
                        siblings,
                        &base,
                        in_prime,
                        !in_prime,
                        memo_arg,
                        shared_active.as_ref(),
                        &mut child_locals,
                    );
                }
                for (param, arg) in def.params.iter().zip(args.iter()) {
                    child_locals.push((param.local, arg.clone()));
                }
                self.eval_expr_inner(ctx, &def.body, view, in_prime, &mut child_locals, depth + 1)
                    .map_err(|err| err.with_frame(def.name.clone(), span))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bool<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        expr: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<bool> {
        let val = self.eval_expr_inner(ctx, expr, view, in_prime, locals, depth)?;
        match val {
            Value::Bool(b) => Ok(b),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected BOOLEAN value".to_owned(),
                },
                expr.span().unwrap_or(span),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_int<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        expr: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<i64> {
        let val = self.eval_expr_inner(ctx, expr, view, in_prime, locals, depth)?;
        match val {
            Value::Int(n) => Ok(n),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected integer value".to_owned(),
                },
                expr.span().unwrap_or(span),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_forall<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<bool> {
        if idx == binders.len() {
            return self.eval_bool(ctx, body, view, in_prime, locals, span, depth);
        }
        let binder = &binders[idx];
        let set_val = self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
        let elems = set_val.enumerate_at(binder.span)?;
        for elem in elems {
            let saved = locals.len();
            let res = (|| {
                bind_pattern(locals, &binder.pattern, &elem, binder.span)?;
                self.eval_forall(
                    ctx,
                    binders,
                    idx + 1,
                    body,
                    view,
                    in_prime,
                    locals,
                    span,
                    depth,
                )
            })();
            locals.truncate(saved);
            if !res? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_exists<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<bool> {
        if idx == binders.len() {
            return self.eval_bool(ctx, body, view, in_prime, locals, span, depth);
        }
        let binder = &binders[idx];
        let set_val = self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
        let elems = set_val.enumerate_at(binder.span)?;
        for elem in elems {
            let saved = locals.len();
            let res = (|| {
                bind_pattern(locals, &binder.pattern, &elem, binder.span)?;
                self.eval_exists(
                    ctx,
                    binders,
                    idx + 1,
                    body,
                    view,
                    in_prime,
                    locals,
                    span,
                    depth,
                )
            })();
            locals.truncate(saved);
            if res? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_choose<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        binder: &'a Binder,
        body: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<Value> {
        let set_val = self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
        match set_val.enumerate_at(binder.span) {
            Ok(elems) => {
                for elem in elems {
                    let saved = locals.len();
                    let matches = (|| {
                        bind_pattern(locals, &binder.pattern, &elem, binder.span)?;
                        self.eval_bool(ctx, body, view, in_prime, locals, span, depth)
                    })();
                    locals.truncate(saved);
                    if matches? {
                        return Ok(elem);
                    }
                }
                Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "CHOOSE found no element satisfying predicate".to_owned(),
                    },
                    span,
                ))
            }
            Err(err) => Err(err),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_set_map<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        map_expr: &'a HirExpr,
        binders: &'a [Binder],
        idx: usize,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        depth: usize,
        out: &mut Vec<Value>,
    ) -> EvalResult<()> {
        if idx == binders.len() {
            out.push(self.eval_expr_inner(ctx, map_expr, view, in_prime, locals, depth)?);
            return Ok(());
        }
        let binder = &binders[idx];
        let set_val = self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
        let elems = set_val.enumerate_at(binder.span)?;
        for elem in elems {
            let saved = locals.len();
            let res = (|| {
                bind_pattern(locals, &binder.pattern, &elem, binder.span)?;
                self.eval_set_map(
                    ctx,
                    map_expr,
                    binders,
                    idx + 1,
                    view,
                    in_prime,
                    locals,
                    depth,
                    out,
                )
            })();
            locals.truncate(saved);
            res?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_func_ctor<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        depth: usize,
        keys_buf: &mut Vec<Value>,
        out: &mut Vec<(Value, Value)>,
    ) -> EvalResult<()> {
        if idx == binders.len() {
            let key = if keys_buf.len() == 1 {
                keys_buf[0].clone()
            } else {
                Value::Seq(Arc::from(keys_buf.as_slice()))
            };
            let val = self.eval_expr_inner(ctx, body, view, in_prime, locals, depth)?;
            out.push((key, val));
            return Ok(());
        }
        let binder = &binders[idx];
        let set_val = self.eval_expr_inner(ctx, &binder.set, view, in_prime, locals, depth)?;
        set_val.ensure_is_set(binder.span)?;
        if !set_val.is_finite() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Cannot construct function over infinite domain".to_owned(),
                },
                binder.span,
            ));
        }
        let elems = set_val.enumerate_at(binder.span)?;
        for elem in elems {
            let saved = locals.len();
            keys_buf.push(elem.clone());
            let res = (|| {
                bind_pattern(locals, &binder.pattern, &elem, binder.span)?;
                self.eval_func_ctor(
                    ctx,
                    binders,
                    idx + 1,
                    body,
                    view,
                    in_prime,
                    locals,
                    depth,
                    keys_buf,
                    out,
                )
            })();
            keys_buf.pop();
            locals.truncate(saved);
            res?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_binop<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        op: BinOp,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<Value> {
        let lval = self.eval_expr_inner(ctx, lhs, view, in_prime, locals, depth)?;
        let rval = self.eval_expr_inner(ctx, rhs, view, in_prime, locals, depth)?;
        match op {
            BinOp::Eq => Ok(Value::Bool(lval.tla_eq(&rval, span)?)),
            BinOp::Neq => Ok(Value::Bool(!lval.tla_eq(&rval, span)?)),
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let (Value::Int(a), Value::Int(b)) = (&lval, &rval) else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Integer comparison requires integer operands".to_owned(),
                        },
                        span,
                    ));
                };
                let res = match op {
                    BinOp::Lt => a < b,
                    BinOp::Le => a <= b,
                    BinOp::Gt => a > b,
                    BinOp::Ge => a >= b,
                    _ => unreachable!(),
                };
                Ok(Value::Bool(res))
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow => {
                eval_arith_binop(op, &lval, &rval, span)
            }
            BinOp::Range => {
                let (Value::Int(lo), Value::Int(hi)) = (&lval, &rval) else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Range `..` requires integer bounds".to_owned(),
                        },
                        span,
                    ));
                };
                Ok(Value::make_int_range(*lo, *hi))
            }
            BinOp::In => Ok(Value::Bool(rval.contains(&lval, span)?)),
            BinOp::NotIn => Ok(Value::Bool(!rval.contains(&lval, span)?)),
            BinOp::Subseteq => Ok(Value::Bool(lval.is_subset_of(&rval, span)?)),
            BinOp::Union => lval.union(&rval, span),
            BinOp::Intersect => lval.intersect(&rval, span),
            BinOp::SetDiff => lval.set_diff(&rval, span),
            BinOp::Concat => {
                let (Value::Seq(a), Value::Seq(b)) = (&lval, &rval) else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Sequence concatenation `\\o` requires two sequences"
                                .to_owned(),
                        },
                        span,
                    ));
                };
                let mut combined = Vec::with_capacity(a.len() + b.len());
                combined.extend(a.iter().cloned());
                combined.extend(b.iter().cloned());
                Ok(Value::Seq(Arc::from(combined)))
            }
            BinOp::MapTo => Value::make_func(vec![(lval, rval)], span),
            BinOp::FuncCombine => lval.func_combine(&rval, span),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_builtin<'a>(
        &'a self,
        ctx: &'a dyn EvalContext,
        op: BuiltinOp,
        args: &'a [HirExpr],
        view: &StateView<'_>,
        in_prime: bool,
        locals: &mut Vec<(LocalId, LocalBinding<'a>)>,
        span: Span,
        depth: usize,
    ) -> EvalResult<Value> {
        let expect_arity = |expected: usize| -> EvalResult<()> {
            if args.len() == expected {
                Ok(())
            } else {
                Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!(
                            "Built-in {op:?} expected {expected} arguments, got {}",
                            args.len()
                        ),
                    },
                    span,
                ))
            }
        };

        match op {
            BuiltinOp::Cardinality => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                Ok(Value::Int(s.cardinality(span)?))
            }
            BuiltinOp::IsFiniteSet => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                Ok(Value::Bool(s.is_finite_set(span)?))
            }
            BuiltinOp::Len => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Len requires a sequence".to_owned(),
                        },
                        span,
                    ));
                };
                let len = i64::try_from(items.len()).map_err(|_| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Sequence length exceeds i64".to_owned(),
                        },
                        span,
                    )
                })?;
                Ok(Value::Int(len))
            }
            BuiltinOp::Head => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Head requires a sequence".to_owned(),
                        },
                        span,
                    ));
                };
                items.first().cloned().ok_or_else(|| {
                    EvalError::new(EvalErrorKind::IndexOutOfBounds { index: 1, len: 0 }, span)
                })
            }
            BuiltinOp::Tail => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Tail requires a sequence".to_owned(),
                        },
                        span,
                    ));
                };
                if items.is_empty() {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Tail applied to empty sequence".to_owned(),
                        },
                        span,
                    ));
                }
                Ok(Value::Seq(Arc::from(&items[1..])))
            }
            BuiltinOp::Append => {
                expect_arity(2)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let elem = self.eval_expr_inner(ctx, &args[1], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Append requires a sequence as first argument".to_owned(),
                        },
                        span,
                    ));
                };
                let mut out = items.to_vec();
                out.push(elem);
                Ok(Value::Seq(Arc::from(out)))
            }
            BuiltinOp::SubSeq => {
                expect_arity(3)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let m = self.eval_int(ctx, &args[1], view, in_prime, locals, span, depth)?;
                let n = self.eval_int(ctx, &args[2], view, in_prime, locals, span, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SubSeq requires a sequence as first argument".to_owned(),
                        },
                        span,
                    ));
                };
                if m > n {
                    return Ok(Value::empty_seq());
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
                Ok(Value::Seq(Arc::from(&items[start..end])))
            }
            BuiltinOp::SelectSeq => {
                expect_arity(2)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SelectSeq requires a sequence as first argument".to_owned(),
                        },
                        span,
                    ));
                };
                let LocalBinding::Call(pred) =
                    self.eval_arg(ctx, &args[1], view, in_prime, locals, depth)?
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SelectSeq second argument must be an operator or LAMBDA"
                                .to_owned(),
                        },
                        span,
                    ));
                };
                if self.callable_arity(ctx, &pred) != 1 {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SelectSeq predicate must take 1 argument".to_owned(),
                        },
                        span,
                    ));
                }
                let mut out = Vec::new();
                for item in items.iter() {
                    let arg = [LocalBinding::Val(item.clone())];
                    let keep =
                        self.invoke_callable(ctx, pred.clone(), &arg, view, in_prime, span, depth)?;
                    match keep {
                        Value::Bool(true) => out.push(item.clone()),
                        Value::Bool(false) => {}
                        _ => {
                            return Err(EvalError::new(
                                EvalErrorKind::TypeError {
                                    message: "SelectSeq predicate must return BOOLEAN".to_owned(),
                                },
                                span,
                            ));
                        }
                    }
                }
                Ok(Value::Seq(Arc::from(out)))
            }
            BuiltinOp::Seq => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                s.ensure_is_set(span)?;
                Ok(Value::make_seq_set(s))
            }
            BuiltinOp::Print => {
                expect_arity(2)?;
                let out_v = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let ret_v = self.eval_expr_inner(ctx, &args[1], view, in_prime, locals, depth)?;
                println!(
                    "{}  {}",
                    out_v.format_tla(ctx.intern()),
                    ret_v.format_tla(ctx.intern())
                );
                let _ = std::io::stdout().flush();
                Ok(ret_v)
            }
            BuiltinOp::PrintT => {
                expect_arity(1)?;
                let out_v = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                println!("{}", out_v.format_tla(ctx.intern()));
                let _ = std::io::stdout().flush();
                Ok(Value::Bool(true))
            }
            BuiltinOp::Assert => {
                expect_arity(2)?;
                let cond_val =
                    self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let msg_val = self.eval_expr_inner(ctx, &args[1], view, in_prime, locals, depth)?;
                let Value::Bool(cond) = cond_val else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Expected BOOLEAN value".to_owned(),
                        },
                        span,
                    ));
                };
                if cond {
                    return Ok(Value::Bool(true));
                }
                let message = match msg_val {
                    Value::Str(sid) => ctx.intern().get_str(sid),
                    other => other.format_tla(ctx.intern()),
                };
                Err(EvalError::new(
                    EvalErrorKind::AssertFailed { message },
                    span,
                ))
            }
            BuiltinOp::Permutations => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let elems = s.enumerate_at(span)?;
                if elems.is_empty() {
                    return Value::make_set(vec![Value::empty_seq()], span);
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
                generate_permutations(&elems, &mut work, 0, &mut perms, span)?;
                Value::make_set(perms, span)
            }
            BuiltinOp::RandomElement => {
                expect_arity(1)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let items = s.enumerate_at(span)?;
                ctx.random_element(&items, span)
            }
            BuiltinOp::SortSeq => {
                expect_arity(2)?;
                let s = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let Value::Seq(items) = s else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SortSeq requires a sequence as first argument".to_owned(),
                        },
                        span,
                    ));
                };
                let LocalBinding::Call(cmp) =
                    self.eval_arg(ctx, &args[1], view, in_prime, locals, depth)?
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SortSeq second argument must be an operator or LAMBDA"
                                .to_owned(),
                        },
                        span,
                    ));
                };
                if self.callable_arity(ctx, &cmp) != 2 {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SortSeq comparator must take 2 arguments".to_owned(),
                        },
                        span,
                    ));
                }
                let sorted = merge_sort_seq(items.as_ref(), &mut |a, b| {
                    let c_args = [LocalBinding::Val(a.clone()), LocalBinding::Val(b.clone())];
                    let res = self.invoke_callable(
                        ctx,
                        cmp.clone(),
                        &c_args,
                        view,
                        in_prime,
                        span,
                        depth,
                    )?;
                    match res {
                        Value::Bool(flag) => Ok(flag),
                        _ => Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "SortSeq comparator must return BOOLEAN".to_owned(),
                            },
                            span,
                        )),
                    }
                })?;
                Ok(Value::Seq(Arc::from(sorted)))
            }
            BuiltinOp::ToString => {
                expect_arity(1)?;
                let v = self.eval_expr_inner(ctx, &args[0], view, in_prime, locals, depth)?;
                let formatted = v.format_tla(ctx.intern());
                Ok(Value::Str(ctx.intern().intern_str(&formatted)))
            }
            BuiltinOp::Any => Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "TLC!Any cannot be evaluated directly".to_owned(),
                },
                span,
            )),
        }
    }
}

impl SpecEvaluator for HirEvaluator {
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
        let view = StateView::Complete {
            cur: state,
            next: next_state,
        };
        let bindings: Vec<LocalBinding<'_>> = args.iter().cloned().map(LocalBinding::Val).collect();
        let span = self.spec.op(ctx.resolve_op(op)).span;
        self.eval_op_with_bindings(ctx, op, &view, in_prime, &bindings, span, 0)
    }

    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value> {
        let view = StateView::Complete {
            cur: state,
            next: next_state,
        };
        let mut locals = Vec::new();
        self.eval_expr_inner(ctx, expr, &view, in_prime, &mut locals, 0)
    }

    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
        let assume = &self.spec.assumes[idx];
        let val = self.eval_hir(ctx, &assume.expr, &[], None, false)?;
        match val {
            Value::Bool(b) => Ok(b),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "ASSUME expression must evaluate to BOOLEAN".to_owned(),
                },
                assume.span,
            )),
        }
    }

    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
        let resolved = ctx.resolve_op(init_op);
        let span = self.spec.op(resolved).span;
        let root = HirExpr::OpCall {
            op: resolved,
            args: Vec::new(),
            span,
        };
        self.generate_init_expr(ctx, &root)
    }

    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        HirEvaluator::generate_init_expr(self, ctx, expr)
    }

    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        let resolved = ctx.resolve_op(next_op);
        let span = self.spec.op(resolved).span;
        let root = HirExpr::OpCall {
            op: resolved,
            args: Vec::new(),
            span,
        };
        self.generate_next_expr(ctx, &root, state)
    }

    fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        HirEvaluator::generate_next_expr(self, ctx, expr, state)
    }

    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool> {
        let mut solver = ActionSolver {
            eval: self,
            ctx,
            is_init: false,
            unprimed: &state.0,
            partial: PartialState::new(self.spec.vars.len()),
            trail: Vec::new(),
            locals: Vec::new(),
            cur_action: None,
            depth: 0,
        };
        let mut found = false;
        let _ = solver.solve_expr(expr, &mut |_| {
            found = true;
            Ok(false)
        })?;
        Ok(found)
    }

    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool> {
        let next_partial: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
        let val = self.eval_hir(ctx, expr, &state.0, Some(&next_partial), false)?;
        match val {
            Value::Bool(b) => Ok(b),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Action predicate must evaluate to BOOLEAN".to_owned(),
                },
                expr.span().unwrap_or_default(),
            )),
        }
    }
}

impl HirEvaluator {
    pub(crate) fn eval_hir_with_locals(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        bound: &[(LocalId, Value)],
    ) -> EvalResult<Value> {
        let view = StateView::Complete {
            cur: state,
            next: next_state,
        };
        let mut locals: Vec<(LocalId, LocalBinding<'_>)> = bound
            .iter()
            .map(|(id, v)| (*id, LocalBinding::Val(v.clone())))
            .collect();
        self.eval_expr_inner(ctx, expr, &view, in_prime, &mut locals, 0)
    }

    pub(crate) fn eval_action_bool_with_locals(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
        bound: &[(LocalId, Value)],
    ) -> EvalResult<bool> {
        let next_partial: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
        let val =
            self.eval_hir_with_locals(ctx, expr, &state.0, Some(&next_partial), false, bound)?;
        match val {
            Value::Bool(b) => Ok(b),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Action predicate must evaluate to BOOLEAN".to_owned(),
                },
                expr.span().unwrap_or_default(),
            )),
        }
    }

    pub(crate) fn check_enabled_with_locals(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        bound: &[(LocalId, Value)],
    ) -> EvalResult<bool> {
        let locals: Vec<(LocalId, LocalBinding<'_>)> = bound
            .iter()
            .map(|(id, v)| (*id, LocalBinding::Val(v.clone())))
            .collect();
        let mut solver = ActionSolver {
            eval: self,
            ctx,
            is_init: false,
            unprimed: &state.0,
            partial: PartialState::new(self.spec.vars.len()),
            trail: Vec::new(),
            locals,
            cur_action: None,
            depth: 0,
        };
        let mut found = false;
        let _ = solver.solve_expr(expr, &mut |_| {
            found = true;
            Ok(false)
        })?;
        Ok(found)
    }
}

struct ActionSolver<'a> {
    eval: &'a HirEvaluator,
    ctx: &'a dyn EvalContext,
    is_init: bool,
    unprimed: &'a [Value],
    partial: PartialState,
    trail: Vec<usize>,
    locals: Vec<(LocalId, LocalBinding<'a>)>,
    cur_action: Option<(String, Span)>,
    depth: usize,
}

impl<'a> ActionSolver<'a> {
    fn eval_expr(&mut self, expr: &'a HirExpr) -> EvalResult<Value> {
        let view = if self.is_init {
            StateView::PartialInit(&self.partial.0)
        } else {
            StateView::Complete {
                cur: self.unprimed,
                next: Some(&self.partial.0),
            }
        };
        self.eval
            .eval_expr_inner(self.ctx, expr, &view, false, &mut self.locals, self.depth)
    }

    fn op_reads_only_bound_init_vars(
        &self,
        op: OpId,
        args: &[HirExpr],
        visited_ops: &mut Vec<OpId>,
        visited_locals: &mut Vec<LocalId>,
    ) -> bool {
        if !args
            .iter()
            .all(|a| self.expr_reads_only_bound_init_vars(a, visited_ops, visited_locals))
        {
            return false;
        }
        let resolved = self.ctx.resolve_op(op);
        if self.ctx.op_is_const(self.eval.spec.as_ref(), resolved)
            || visited_ops.contains(&resolved)
        {
            return true;
        }
        visited_ops.push(resolved);
        let ok = match &self.eval.spec.op(resolved).body {
            OpBody::Expr(b) => self.expr_reads_only_bound_init_vars(b, visited_ops, visited_locals),
            OpBody::Constant(_) | OpBody::Extern(_) => true,
        };
        visited_ops.pop();
        ok
    }

    fn expr_reads_only_bound_init_vars(
        &self,
        expr: &HirExpr,
        visited_ops: &mut Vec<OpId>,
        visited_locals: &mut Vec<LocalId>,
    ) -> bool {
        if !self.is_init {
            return true;
        }
        match expr {
            HirExpr::StateVar { var, .. } => self
                .partial
                .0
                .get(usize::from(var.0))
                .is_some_and(Option::is_some),
            HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) | HirExpr::Enabled(_, _) => false,
            HirExpr::LocalVar { local, .. } => match find_local(&self.locals, *local) {
                Some(LocalBinding::Lazy(thunk)) => {
                    if !thunk.memoize || visited_locals.contains(local) {
                        return thunk.memoize;
                    }
                    visited_locals.push(*local);
                    let ok = self.expr_reads_only_bound_init_vars(
                        thunk.expr,
                        visited_ops,
                        visited_locals,
                    );
                    visited_locals.pop();
                    ok
                }
                _ => true,
            },
            HirExpr::LocalCall { local, args, .. } => {
                if !args
                    .iter()
                    .all(|a| self.expr_reads_only_bound_init_vars(a, visited_ops, visited_locals))
                {
                    return false;
                }
                match find_local(&self.locals, *local) {
                    Some(LocalBinding::Call(Callable::LocalOp { def, .. })) => {
                        if visited_locals.contains(&def.local) {
                            return true;
                        }
                        visited_locals.push(def.local);
                        let ok = self.expr_reads_only_bound_init_vars(
                            &def.body,
                            visited_ops,
                            visited_locals,
                        );
                        visited_locals.pop();
                        ok
                    }
                    Some(LocalBinding::Call(Callable::Lambda { body, .. })) => {
                        self.expr_reads_only_bound_init_vars(body, visited_ops, visited_locals)
                    }
                    Some(LocalBinding::Call(Callable::OpRef(op))) => {
                        self.op_reads_only_bound_init_vars(*op, &[], visited_ops, visited_locals)
                    }
                    _ => false,
                }
            }
            HirExpr::OpCall { op, args, .. } => {
                self.op_reads_only_bound_init_vars(*op, args, visited_ops, visited_locals)
            }
            HirExpr::Const { op, .. } => {
                self.op_reads_only_bound_init_vars(*op, &[], visited_ops, visited_locals)
            }
            _ => {
                let mut ok = true;
                visit_hir_children(expr, &mut |child| {
                    if ok
                        && !self.expr_reads_only_bound_init_vars(child, visited_ops, visited_locals)
                    {
                        ok = false;
                    }
                });
                ok
            }
        }
    }

    fn expr_uses_non_state_local(&self, expr: &HirExpr, visited: &mut Vec<LocalId>) -> bool {
        if matches!(expr, HirExpr::Enabled(_, _)) {
            return false;
        }
        if let HirExpr::LocalCall { local, .. } = expr {
            let body_bad = match find_local(&self.locals, *local) {
                Some(LocalBinding::Call(Callable::OpRef(op))) => {
                    !self.ctx.op_is_state_or_const(self.eval.spec.as_ref(), *op)
                }
                Some(LocalBinding::Call(Callable::Lambda { body, .. })) => {
                    eistla_ir::expr_level(
                        self.eval.spec.as_ref(),
                        &|o| self.ctx.resolve_op(o),
                        body,
                    ) > OpLevel::State
                        || self.expr_uses_non_state_local(body, visited)
                }
                Some(LocalBinding::Call(Callable::LocalOp { def, .. })) => {
                    if visited.contains(&def.local) {
                        false
                    } else {
                        visited.push(def.local);
                        let bad = eistla_ir::expr_level(
                            self.eval.spec.as_ref(),
                            &|o| self.ctx.resolve_op(o),
                            &def.body,
                        ) > OpLevel::State
                            || self.expr_uses_non_state_local(&def.body, visited);
                        visited.pop();
                        bad
                    }
                }
                _ => true,
            };
            if body_bad {
                return true;
            }
        }
        let mut found = false;
        visit_hir_children(expr, &mut |child| {
            if !found && self.expr_uses_non_state_local(child, visited) {
                found = true;
            }
        });
        found
    }

    fn eval_args_list(&mut self, args: &'a [HirExpr]) -> EvalResult<Vec<LocalBinding<'a>>> {
        let view = if self.is_init {
            StateView::PartialInit(&self.partial.0)
        } else {
            StateView::Complete {
                cur: self.unprimed,
                next: Some(&self.partial.0),
            }
        };
        let mut out = Vec::with_capacity(args.len());
        for arg in args {
            let b =
                self.eval
                    .eval_arg(self.ctx, arg, &view, false, &mut self.locals, self.depth)?;
            out.push(b);
        }
        Ok(out)
    }

    fn eval_bool(&mut self, expr: &'a HirExpr, fallback_span: Span) -> EvalResult<bool> {
        let val = self.eval_expr(expr)?;
        match val {
            Value::Bool(b) => Ok(b),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected BOOLEAN value".to_owned(),
                },
                expr.span().unwrap_or(fallback_span),
            )),
        }
    }

    fn bind_var(&mut self, var: VarId, val: Value) {
        let idx = usize::from(var.0);
        debug_assert!(self.partial.0[idx].is_none());
        self.partial.0[idx] = Some(val);
        self.trail.push(idx);
    }

    fn rollback(&mut self, mark: usize) {
        while self.trail.len() > mark {
            let idx = self.trail.pop().expect("trail non-empty");
            self.partial.0[idx] = None;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn solve_expr(
        &mut self,
        expr: &'a HirExpr,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        match expr {
            HirExpr::Bool(true) => cont(self),
            HirExpr::Bool(false) => Ok(true),
            HirExpr::And(items, _) => self.solve_conj(items, 0, cont),
            HirExpr::Or(items, _) => {
                for item in items {
                    let trail_mark = self.trail.len();
                    let saved_action = self.cur_action.clone();
                    if !self.is_init
                        && self.cur_action.is_none()
                        && let Some(label) = self.infer_action_label(item)
                    {
                        self.cur_action = Some(label);
                    }
                    let res = self.solve_expr(item, cont);
                    self.cur_action = saved_action;
                    self.rollback(trail_mark);
                    if !res? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            HirExpr::Exists { binders, body, .. } => self.solve_exists(binders, 0, body, cont),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                if self.eval_bool(cond, *span)? {
                    self.solve_expr(then_br, cont)
                } else {
                    self.solve_expr(else_br, cont)
                }
            }
            HirExpr::Case { arms, other, span } => {
                for (cond, body) in arms {
                    if self.eval_bool(cond, *span)? {
                        return self.solve_expr(body, cont);
                    }
                }
                if let Some(o) = other {
                    self.solve_expr(o, cont)
                } else {
                    Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "CASE expression had no matching arm and no OTHER".to_owned(),
                        },
                        *span,
                    ))
                }
            }
            HirExpr::Implies(lhs, rhs, span) => {
                if self.eval_bool(lhs, *span)? {
                    self.solve_expr(rhs, cont)
                } else {
                    cont(self)
                }
            }
            HirExpr::Let { defs, body, .. } => {
                let saved_locals = self.locals.len();
                let mut i = 0usize;
                while i < defs.len() {
                    let self_or_forward_ref =
                        defs[i..].iter().any(|d| defs[i].body.uses_local(d.local));
                    if defs[i].params.is_empty() && !self_or_forward_ref {
                        let all_captured_memo = self
                            .locals
                            .iter()
                            .all(|(_, b)| !matches!(b, LocalBinding::Lazy(t) if !t.memoize));
                        let memoize = all_captured_memo
                            && !self.expr_uses_non_state_local(&defs[i].body, &mut Vec::new())
                            && eistla_ir::expr_level(
                                self.eval.spec.as_ref(),
                                &|op| self.ctx.resolve_op(op),
                                &defs[i].body,
                            ) <= OpLevel::State
                            && self.expr_reads_only_bound_init_vars(
                                &defs[i].body,
                                &mut Vec::new(),
                                &mut Vec::new(),
                            );
                        let val = LocalBinding::Lazy(Rc::new(LazyThunk {
                            expr: &defs[i].body,
                            captured: self.locals.clone(),
                            siblings: &[],
                            shared_memos: None,
                            active_slot: None,
                            in_prime: false,
                            memoize,
                            cached: Rc::new(RefCell::new(None)),
                        }));
                        self.locals.push((defs[i].local, val));
                        i += 1;
                    } else {
                        let end = LocalOpDef::mutual_group_end(defs, i);
                        if end - i >= 2 || (end - i == 1 && defs[i].params.is_empty()) {
                            let base = self.locals.clone();
                            let sibs = &defs[i..end];
                            HirEvaluator::push_recursive_siblings(
                                sibs,
                                &base,
                                false,
                                false,
                                None,
                                None,
                                &mut self.locals,
                            );
                        } else {
                            let def = &defs[i];
                            let captured = self.locals.clone();
                            self.locals.push((
                                def.local,
                                LocalBinding::Call(Callable::LocalOp {
                                    def,
                                    siblings: &[],
                                    captured,
                                    shared_memos: None,
                                    shared_active: None,
                                }),
                            ));
                        }
                        i = end;
                    }
                }
                let res = self.solve_expr(body, cont);
                self.locals.truncate(saved_locals);
                res
            }
            HirExpr::OpCall { op, args, span } => {
                if self.depth > MAX_RECURSION_DEPTH {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Maximum operator recursion depth exceeded".to_owned(),
                        },
                        *span,
                    ));
                }
                let resolved = self.ctx.resolve_op(*op);
                let op_def = self.eval.spec.op(resolved);
                if args.len() != op_def.params.len() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: format!(
                                "Operator `{}` expected {} arguments, got {}",
                                op_def.name,
                                op_def.params.len(),
                                args.len()
                            ),
                        },
                        *span,
                    ));
                }
                match &op_def.body {
                    OpBody::Expr(op_body) => {
                        if args.is_empty()
                            && self.ctx.op_is_const(self.eval.spec.as_ref(), resolved)
                        {
                            if self.eval_bool(expr, *span)? {
                                return cont(self);
                            }
                            return Ok(true);
                        }
                        let eval_args = self.eval_args_list(args)?;
                        let mut callee_locals = Vec::with_capacity(op_def.params.len());
                        for (param, arg) in op_def.params.iter().zip(eval_args) {
                            callee_locals.push((param.local, arg));
                        }
                        let saved_action = self.cur_action.clone();
                        if !self.is_init
                            && self.cur_action.is_none()
                            && op_def.level == OpLevel::Action
                            && !matches!(
                                op_body,
                                HirExpr::Or(_, _) | HirExpr::And(_, _) | HirExpr::Exists { .. }
                            )
                        {
                            self.cur_action = Some((op_def.name.clone(), op_def.span));
                        }
                        let res = self
                            .solve_with_frame(callee_locals, op_body, cont)
                            .map_err(|err| err.with_frame(op_def.name.clone(), *span));
                        self.cur_action = saved_action;
                        res
                    }
                    OpBody::Constant(_) | OpBody::Extern(_) => {
                        if self.eval_bool(expr, *span)? {
                            cont(self)
                        } else {
                            Ok(true)
                        }
                    }
                }
            }
            HirExpr::LocalCall { local, args, span } => {
                if self.depth > MAX_RECURSION_DEPTH {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Maximum recursion depth exceeded".to_owned(),
                        },
                        *span,
                    ));
                }
                let eval_args = self.eval_args_list(args)?;
                let Some(LocalBinding::Call(callable)) = find_local(&self.locals, *local).cloned()
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Local call target is not an operator".to_owned(),
                        },
                        *span,
                    ));
                };
                match callable {
                    Callable::OpRef(op) => {
                        let resolved = self.ctx.resolve_op(op);
                        let op_def = self.eval.spec.op(resolved);
                        match &op_def.body {
                            OpBody::Expr(op_body) => {
                                let mut callee_locals = Vec::with_capacity(op_def.params.len());
                                for (param, arg) in op_def.params.iter().zip(eval_args) {
                                    callee_locals.push((param.local, arg));
                                }
                                self.solve_with_frame(callee_locals, op_body, cont)
                                    .map_err(|err| err.with_frame(op_def.name.clone(), *span))
                            }
                            OpBody::Constant(_) | OpBody::Extern(_) => {
                                if self.eval_bool(expr, *span)? {
                                    cont(self)
                                } else {
                                    Ok(true)
                                }
                            }
                        }
                    }
                    Callable::Lambda {
                        params,
                        body,
                        captured,
                    } => {
                        if params.len() != eval_args.len() {
                            return Err(EvalError::new(
                                EvalErrorKind::TypeError {
                                    message: "LAMBDA argument count mismatch".to_owned(),
                                },
                                *span,
                            ));
                        }
                        let mut callee_locals = captured;
                        for (pid, arg) in params.iter().zip(eval_args) {
                            callee_locals.push((*pid, arg));
                        }
                        self.solve_with_frame(callee_locals, body, cont)
                    }
                    Callable::LocalOp {
                        def,
                        siblings,
                        captured,
                        shared_memos: _,
                        shared_active,
                    } => {
                        if def.params.len() != eval_args.len() {
                            return Err(EvalError::new(
                                EvalErrorKind::TypeError {
                                    message: format!(
                                        "Local `{}` argument count mismatch",
                                        def.name
                                    ),
                                },
                                *span,
                            ));
                        }
                        let mut callee_locals = captured;
                        if siblings.is_empty() {
                            callee_locals.push((
                                def.local,
                                LocalBinding::Call(Callable::LocalOp {
                                    def,
                                    siblings: &[],
                                    captured: callee_locals.clone(),
                                    shared_memos: None,
                                    shared_active: None,
                                }),
                            ));
                        } else {
                            let base = callee_locals.clone();
                            HirEvaluator::push_recursive_siblings(
                                siblings,
                                &base,
                                false,
                                false,
                                None,
                                shared_active.as_ref(),
                                &mut callee_locals,
                            );
                        }
                        for (param, arg) in def.params.iter().zip(eval_args) {
                            callee_locals.push((param.local, arg));
                        }
                        self.solve_with_frame(callee_locals, &def.body, cont)
                            .map_err(|err| err.with_frame(def.name.clone(), *span))
                    }
                }
            }
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs,
                rhs,
                span,
            } => self.solve_eq(expr, lhs, rhs, *span, cont),
            HirExpr::BinOp {
                op: BinOp::In,
                lhs,
                rhs,
                span,
            } => self.solve_in(expr, lhs, rhs, *span, cont),
            HirExpr::Unchanged(inner, span) => {
                if self.is_init {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "UNCHANGED is invalid inside Init".to_owned(),
                        },
                        *span,
                    ));
                }
                let mut visited = Vec::new();
                self.check_unchanged_no_prime(inner, *span, self.depth, &mut visited)?;
                let trail_mark = self.trail.len();
                let ok = self.apply_unchanged(inner)?;
                let res = if ok { cont(self) } else { Ok(true) };
                self.rollback(trail_mark);
                res
            }
            HirExpr::LocalVar { local, span } => {
                if let Some(LocalBinding::Lazy(thunk)) = find_local(&self.locals, *local).cloned()
                    && !thunk.in_prime
                    && !thunk.memoize
                {
                    if self.depth > MAX_RECURSION_DEPTH {
                        return Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Maximum recursion depth exceeded".to_owned(),
                            },
                            *span,
                        ));
                    }
                    let _active_guard = if let Some((ref act, idx)) = thunk.active_slot {
                        if act[idx].get() {
                            return Err(EvalError::new(
                                EvalErrorKind::EvalFailure {
                                    message: "Maximum recursion depth exceeded".to_owned(),
                                },
                                *span,
                            ));
                        }
                        act[idx].set(true);
                        Some(ThunkActiveGuard(&act[idx]))
                    } else {
                        None
                    };
                    let mut sub = thunk.captured.clone();
                    if !thunk.siblings.is_empty() {
                        HirEvaluator::push_recursive_siblings(
                            thunk.siblings,
                            &thunk.captured,
                            false,
                            false,
                            None,
                            thunk.active_slot.as_ref().map(|(a, _)| a),
                            &mut sub,
                        );
                    }
                    let mut guarded_cont = |s: &mut Self| -> EvalResult<bool> {
                        let _pause = thunk.active_slot.as_ref().map(|(act, idx)| {
                            act[*idx].set(false);
                            PauseActiveGuard(&act[*idx])
                        });
                        cont(s)
                    };
                    return self.solve_with_frame(sub, thunk.expr, &mut guarded_cont);
                }
                if self.eval_bool(expr, *span)? {
                    cont(self)
                } else {
                    Ok(true)
                }
            }
            _ => {
                let sp = expr.span().unwrap_or_default();
                if self.eval_bool(expr, sp)? {
                    cont(self)
                } else {
                    Ok(true)
                }
            }
        }
    }

    fn solve_conj(
        &mut self,
        items: &'a [HirExpr],
        idx: usize,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if idx == items.len() {
            return cont(self);
        }
        self.solve_expr(&items[idx], &mut |this| {
            this.solve_conj(items, idx + 1, cont)
        })
    }

    fn solve_with_frame(
        &mut self,
        callee_locals: Vec<(LocalId, LocalBinding<'a>)>,
        body: &'a HirExpr,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        let mut saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        self.depth += 1;
        let res = {
            let mut wrap_cont = |s: &mut Self| -> EvalResult<bool> {
                let inner = std::mem::replace(&mut s.locals, std::mem::take(&mut saved_locals));
                let r = cont(s);
                saved_locals = std::mem::replace(&mut s.locals, inner);
                r
            };
            self.solve_expr(body, &mut wrap_cont)
        };
        self.depth -= 1;
        self.locals = saved_locals;
        res
    }

    fn solve_exists(
        &mut self,
        binders: &'a [Binder],
        idx: usize,
        body: &'a HirExpr,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if idx == binders.len() {
            return self.solve_expr(body, cont);
        }
        let binder = &binders[idx];
        let set_val = self.eval_expr(&binder.set)?;
        let elems = set_val.enumerate_at(binder.span)?;
        for elem in elems {
            let saved_locals = self.locals.len();
            let trail_mark = self.trail.len();
            let res = (|| {
                bind_pattern(&mut self.locals, &binder.pattern, &elem, binder.span)?;
                self.solve_exists(binders, idx + 1, body, cont)
            })();
            self.rollback(trail_mark);
            self.locals.truncate(saved_locals);
            if !res? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn solve_eq(
        &mut self,
        full_expr: &'a HirExpr,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        let target_lhs = self.extract_assign_var(lhs);
        if let Some(var) = target_lhs
            && self.partial.0[usize::from(var.0)].is_none()
        {
            let val = self.eval_expr(rhs)?;
            let mark = self.trail.len();
            self.bind_var(var, val);
            let res = cont(self);
            self.rollback(mark);
            return res;
        }
        let target_rhs = self.extract_assign_var(rhs);
        if let Some(var) = target_rhs
            && self.partial.0[usize::from(var.0)].is_none()
        {
            let val = self.eval_expr(lhs)?;
            let mark = self.trail.len();
            self.bind_var(var, val);
            let res = cont(self);
            self.rollback(mark);
            return res;
        }
        if self.eval_bool(full_expr, span)? {
            cont(self)
        } else {
            Ok(true)
        }
    }

    fn solve_in(
        &mut self,
        full_expr: &'a HirExpr,
        lhs: &'a HirExpr,
        rhs: &'a HirExpr,
        span: Span,
        cont: &mut dyn FnMut(&mut Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if let Some(var) = self.extract_assign_var(lhs)
            && self.partial.0[usize::from(var.0)].is_none()
        {
            let set_val = self.eval_expr(rhs)?;
            let elems = set_val.enumerate_at(span)?;
            for elem in elems {
                let mark = self.trail.len();
                self.bind_var(var, elem);
                let res = cont(self);
                self.rollback(mark);
                if !res? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if self.eval_bool(full_expr, span)? {
            cont(self)
        } else {
            Ok(true)
        }
    }

    fn resolve_state_var_in(
        &self,
        expr: &HirExpr,
        locals: &[(LocalId, LocalBinding<'_>)],
        depth: usize,
    ) -> Option<VarId> {
        if depth > MAX_RECURSION_DEPTH {
            return None;
        }
        match expr {
            HirExpr::StateVar { var, .. } => Some(*var),
            HirExpr::OpCall { op, args, .. } if args.is_empty() => {
                let resolved = self.ctx.resolve_op(*op);
                let OpBody::Expr(inner) = &self.eval.spec.op(resolved).body else {
                    return None;
                };
                self.resolve_state_var_in(inner, &[], depth + 1)
            }
            HirExpr::LocalVar { local, .. } => {
                if let Some(LocalBinding::Lazy(t)) = find_local(locals, *local)
                    && !t.in_prime
                {
                    let _active_guard = if let Some((ref act, idx)) = t.active_slot {
                        if act[idx].get() {
                            return None;
                        }
                        act[idx].set(true);
                        Some(ThunkActiveGuard(&act[idx]))
                    } else {
                        None
                    };
                    if t.siblings.is_empty() {
                        self.resolve_state_var_in(t.expr, &t.captured, depth + 1)
                    } else {
                        let mut sub = t.captured.clone();
                        HirEvaluator::push_recursive_siblings(
                            t.siblings,
                            &t.captured,
                            false,
                            false,
                            None,
                            t.active_slot.as_ref().map(|(a, _)| a),
                            &mut sub,
                        );
                        self.resolve_state_var_in(t.expr, &sub, depth + 1)
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn extract_assign_var_in(
        &self,
        expr: &HirExpr,
        locals: &[(LocalId, LocalBinding<'_>)],
        depth: usize,
    ) -> Option<VarId> {
        if depth > MAX_RECURSION_DEPTH {
            return None;
        }
        if self.is_init {
            self.resolve_state_var_in(expr, locals, depth)
        } else {
            match expr {
                HirExpr::Prime(inner, _) => self.resolve_state_var_in(inner, locals, depth),
                HirExpr::OpCall { op, args, .. } if args.is_empty() => {
                    let resolved = self.ctx.resolve_op(*op);
                    let OpBody::Expr(inner) = &self.eval.spec.op(resolved).body else {
                        return None;
                    };
                    self.extract_assign_var_in(inner, &[], depth + 1)
                }
                HirExpr::LocalVar { local, .. } => {
                    if let Some(LocalBinding::Lazy(t)) = find_local(locals, *local) {
                        let _active_guard = if let Some((ref act, idx)) = t.active_slot {
                            if act[idx].get() {
                                return None;
                            }
                            act[idx].set(true);
                            Some(ThunkActiveGuard(&act[idx]))
                        } else {
                            None
                        };
                        if t.siblings.is_empty() {
                            if t.in_prime {
                                self.resolve_state_var_in(t.expr, &t.captured, depth + 1)
                            } else {
                                self.extract_assign_var_in(t.expr, &t.captured, depth + 1)
                            }
                        } else {
                            let mut sub = t.captured.clone();
                            HirEvaluator::push_recursive_siblings(
                                t.siblings,
                                &t.captured,
                                false,
                                false,
                                None,
                                t.active_slot.as_ref().map(|(a, _)| a),
                                &mut sub,
                            );
                            if t.in_prime {
                                self.resolve_state_var_in(t.expr, &sub, depth + 1)
                            } else {
                                self.extract_assign_var_in(t.expr, &sub, depth + 1)
                            }
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
    }

    fn extract_assign_var(&self, expr: &HirExpr) -> Option<VarId> {
        self.extract_assign_var_in(expr, &self.locals, 0)
    }

    fn check_unchanged_no_prime(
        &self,
        expr: &HirExpr,
        span: Span,
        depth: usize,
        visited: &mut Vec<OpId>,
    ) -> EvalResult<()> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Maximum operator recursion depth exceeded".to_owned(),
                },
                span,
            ));
        }
        match expr {
            HirExpr::Prime(_, s) | HirExpr::Unchanged(_, s) => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Nested prime (`''`) is invalid".to_owned(),
                },
                *s,
            )),
            HirExpr::Enabled(_, _) => Ok(()),
            HirExpr::OpCall { op, args, .. } => {
                for a in args {
                    self.check_unchanged_no_prime(a, span, depth, visited)?;
                }
                if args.is_empty() {
                    let resolved = self.ctx.resolve_op(*op);
                    if visited.contains(&resolved) {
                        return Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Maximum operator recursion depth exceeded".to_owned(),
                            },
                            span,
                        ));
                    }
                    if let OpBody::Expr(inner) = &self.eval.spec.op(resolved).body {
                        visited.push(resolved);
                        let res = self.check_unchanged_no_prime(inner, span, depth + 1, visited);
                        visited.pop();
                        res?;
                    }
                }
                Ok(())
            }
            _ => {
                let mut res = Ok(());
                visit_hir_children(expr, &mut |child| {
                    if res.is_ok() {
                        res = self.check_unchanged_no_prime(child, span, depth, visited);
                    }
                });
                res
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn apply_unchanged(&mut self, expr: &'a HirExpr) -> EvalResult<bool> {
        match expr {
            HirExpr::StateVar { var, span } => {
                let idx = usize::from(var.0);
                let cur_val = &self.unprimed[idx];
                match &self.partial.0[idx] {
                    None => {
                        self.bind_var(*var, cur_val.clone());
                        Ok(true)
                    }
                    Some(existing) => existing.tla_eq(cur_val, *span),
                }
            }
            HirExpr::LocalVar { local, span } => {
                if let Some(LocalBinding::Lazy(t)) = find_local(&self.locals, *local).cloned()
                    && !t.in_prime
                {
                    if self.depth > MAX_RECURSION_DEPTH {
                        return Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Maximum operator recursion depth exceeded".to_owned(),
                            },
                            *span,
                        ));
                    }
                    let _active_guard = if let Some((ref act, idx)) = t.active_slot {
                        if act[idx].get() {
                            return Err(EvalError::new(
                                EvalErrorKind::EvalFailure {
                                    message: "Maximum operator recursion depth exceeded".to_owned(),
                                },
                                *span,
                            ));
                        }
                        act[idx].set(true);
                        Some(ThunkActiveGuard(&act[idx]))
                    } else {
                        None
                    };
                    let mut visited = Vec::new();
                    self.check_unchanged_no_prime(t.expr, *span, self.depth + 1, &mut visited)?;
                    let mut sub_locals = t.captured.clone();
                    if !t.siblings.is_empty() {
                        HirEvaluator::push_recursive_siblings(
                            t.siblings,
                            &t.captured,
                            false,
                            false,
                            None,
                            t.active_slot.as_ref().map(|(a, _)| a),
                            &mut sub_locals,
                        );
                    }
                    let saved_locals = std::mem::replace(&mut self.locals, sub_locals);
                    self.depth += 1;
                    let res = self.apply_unchanged(t.expr);
                    self.depth -= 1;
                    self.locals = saved_locals;
                    return res;
                }
                let cur_val = self.eval_expr(expr)?;
                let view = if self.is_init {
                    StateView::PartialInit(&self.partial.0)
                } else {
                    StateView::Complete {
                        cur: self.unprimed,
                        next: Some(&self.partial.0),
                    }
                };
                let mut locals = self.locals.clone();
                let nxt_val = self.eval.eval_expr_inner(
                    self.ctx,
                    expr,
                    &view,
                    true,
                    &mut locals,
                    self.depth,
                )?;
                cur_val.tla_eq(&nxt_val, *span)
            }
            HirExpr::Tuple(items, _) => {
                for item in items {
                    if !self.apply_unchanged(item)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            HirExpr::OpCall { op, args, span } if args.is_empty() => {
                if self.depth > MAX_RECURSION_DEPTH {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Maximum operator recursion depth exceeded".to_owned(),
                        },
                        *span,
                    ));
                }
                let resolved = self.ctx.resolve_op(*op);
                if let OpBody::Expr(inner) = &self.eval.spec.op(resolved).body {
                    let saved_locals = std::mem::take(&mut self.locals);
                    self.depth += 1;
                    let res = self.apply_unchanged(inner);
                    self.depth -= 1;
                    self.locals = saved_locals;
                    return res;
                }
                let cur_val = self.eval_expr(expr)?;
                let view = if self.is_init {
                    StateView::PartialInit(&self.partial.0)
                } else {
                    StateView::Complete {
                        cur: self.unprimed,
                        next: Some(&self.partial.0),
                    }
                };
                let mut locals = self.locals.clone();
                let nxt_val = self.eval.eval_expr_inner(
                    self.ctx,
                    expr,
                    &view,
                    true,
                    &mut locals,
                    self.depth,
                )?;
                cur_val.tla_eq(&nxt_val, *span)
            }
            _ => {
                let cur_val = self.eval_expr(expr)?;
                let view = if self.is_init {
                    StateView::PartialInit(&self.partial.0)
                } else {
                    StateView::Complete {
                        cur: self.unprimed,
                        next: Some(&self.partial.0),
                    }
                };
                let mut locals = self.locals.clone();
                let nxt_val = self.eval.eval_expr_inner(
                    self.ctx,
                    expr,
                    &view,
                    true,
                    &mut locals,
                    self.depth,
                )?;
                cur_val.tla_eq(&nxt_val, expr.span().unwrap_or_default())
            }
        }
    }

    fn infer_action_label(&self, expr: &'a HirExpr) -> Option<(String, Span)> {
        match expr {
            HirExpr::OpCall { op, .. } => {
                let resolved = self.ctx.resolve_op(*op);
                let def = self.eval.spec.op(resolved);
                if def.level == OpLevel::Action {
                    Some((def.name.clone(), def.span))
                } else {
                    None
                }
            }
            HirExpr::Exists { body, .. } | HirExpr::Let { body, .. } => {
                self.infer_action_label(body)
            }
            HirExpr::And(items, _) => items.iter().find_map(|e| self.infer_action_label(e)),
            _ => None,
        }
    }
}

const MAX_ACTION_DISJUNCTS: usize = 64;

fn collect_action_disjuncts(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    depth: usize,
) -> Vec<HirExpr> {
    if depth >= 32 {
        return vec![expr.clone()];
    }
    match expr {
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let resolved = ctx.resolve_op(*op);
            if let OpBody::Expr(inner) = &spec.op(resolved).body {
                let sub = collect_action_disjuncts(spec, ctx, inner, depth + 1);
                if sub.len() > 1 {
                    return sub;
                }
            }
            vec![expr.clone()]
        }
        HirExpr::Or(branches, _) => {
            let mut out = Vec::with_capacity(branches.len());
            for (idx, b) in branches.iter().enumerate() {
                let remaining_direct = branches.len() - idx - 1;
                let sub = collect_action_disjuncts(spec, ctx, b, depth + 1);
                if out.len() + sub.len() + remaining_direct <= MAX_ACTION_DISJUNCTS {
                    out.extend(sub);
                } else {
                    out.push(b.clone());
                }
            }
            out
        }
        _ => vec![expr.clone()],
    }
}

fn eval_arith_binop(op: BinOp, lval: &Value, rval: &Value, span: Span) -> EvalResult<Value> {
    let (Value::Int(a), Value::Int(b)) = (lval, rval) else {
        return Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: "Arithmetic operator requires integer operands".to_owned(),
            },
            span,
        ));
    };
    match op {
        BinOp::Add => a.checked_add(*b).map(Value::Int).ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Integer overflow in +".to_owned(),
                },
                span,
            )
        }),
        BinOp::Sub => a.checked_sub(*b).map(Value::Int).ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Integer overflow in -".to_owned(),
                },
                span,
            )
        }),
        BinOp::Mul => a.checked_mul(*b).map(Value::Int).ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Integer overflow in *".to_owned(),
                },
                span,
            )
        }),
        BinOp::IntDiv => floor_div(*a, *b, span).map(Value::Int),
        BinOp::Mod => tla_mod(*a, *b, span).map(Value::Int),
        BinOp::Pow => {
            let Ok(exp) = u32::try_from(*b) else {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Exponent in ^ must be a non-negative u32 integer".to_owned(),
                    },
                    span,
                ));
            };
            a.checked_pow(exp).map(Value::Int).ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Integer overflow in ^".to_owned(),
                    },
                    span,
                )
            })
        }
        _ => unreachable!(),
    }
}

fn find_local<'a, 'b>(
    locals: &'b [(LocalId, LocalBinding<'a>)],
    id: LocalId,
) -> Option<&'b LocalBinding<'a>> {
    locals
        .iter()
        .rev()
        .find_map(|(k, v)| if *k == id { Some(v) } else { None })
}

fn bind_pattern(
    locals: &mut Vec<(LocalId, LocalBinding<'_>)>,
    pattern: &BinderPattern,
    elem: &Value,
    span: Span,
) -> EvalResult<()> {
    match pattern {
        BinderPattern::Single(id) => {
            locals.push((*id, LocalBinding::Val(elem.clone())));
            Ok(())
        }
        BinderPattern::Tuple(ids) => {
            let Value::Seq(items) = elem else {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Tuple binder requires sequence/tuple elements".to_owned(),
                    },
                    span,
                ));
            };
            if items.len() != ids.len() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!(
                            "Tuple binder expected {} elements, got {}",
                            ids.len(),
                            items.len()
                        ),
                    },
                    span,
                ));
            }
            for (id, item) in ids.iter().zip(items.iter()) {
                locals.push((*id, LocalBinding::Val(item.clone())));
            }
            Ok(())
        }
    }
}

fn generate_permutations(
    domain: &[Value],
    work: &mut [Value],
    pos: usize,
    out: &mut Vec<Value>,
    span: Span,
) -> EvalResult<()> {
    if pos == work.len() {
        let pairs: Vec<(Value, Value)> = domain.iter().cloned().zip(work.iter().cloned()).collect();
        out.push(Value::make_func(pairs, span)?);
        return Ok(());
    }
    for i in pos..work.len() {
        work.swap(pos, i);
        generate_permutations(domain, work, pos + 1, out, span)?;
        work.swap(pos, i);
    }
    Ok(())
}

fn merge_sort_seq<F>(items: &[Value], cmp: &mut F) -> EvalResult<Vec<Value>>
where
    F: FnMut(&Value, &Value) -> EvalResult<bool>,
{
    if items.len() <= 1 {
        return Ok(items.to_vec());
    }
    let mid = items.len() / 2;
    let left = merge_sort_seq(&items[..mid], cmp)?;
    let right = merge_sort_seq(&items[mid..], cmp)?;
    let mut merged = Vec::with_capacity(items.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < left.len() && j < right.len() {
        if cmp(&left[i], &right[j])? {
            merged.push(left[i].clone());
            i += 1;
        } else {
            merged.push(right[j].clone());
            j += 1;
        }
    }
    merged.extend_from_slice(&left[i..]);
    merged.extend_from_slice(&right[j..]);
    Ok(merged)
}

/// Checks all `ASSUME` statements in `eval.spec().assumes`.
///
/// Returns `Ok(None)` if all assumptions pass, or `Ok(Some(Violation))` if an
/// assumption evaluates to `FALSE` or raises an evaluation error.
#[must_use]
pub fn check_assumptions(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
) -> Option<eistla_ir::Violation> {
    let assumes = &eval.spec().assumes;
    for (idx, assume) in assumes.iter().enumerate() {
        match eval.eval_assume(ctx, idx) {
            Ok(true) => {}
            Ok(false) => {
                return Some(eistla_ir::Violation::AssumptionFalse { span: assume.span });
            }
            Err(err) => {
                return Some(eistla_ir::Violation::AssumptionEvalError {
                    span: assume.span,
                    message: err.message(),
                });
            }
        }
    }
    None
}

/// Resolves `.cfg` `SPECIFICATION` or `INIT` / `NEXT` directives into concrete
/// `Init` and `Next` expressions alongside any fairness formulas.
pub struct ResolvedSpec {
    pub init_op: Option<OpId>,
    pub init_expr: HirExpr,
    pub next_op: Option<OpId>,
    pub next_expr: Option<HirExpr>,
    pub fairness: Vec<(bool, HirExpr, HirExpr)>,
    pub quantified_fairness: Vec<HirExpr>,
    pub constraints: Vec<OpId>,
    pub action_constraints: Vec<OpId>,
    pub view: Option<OpId>,
    pub postcondition: Option<OpId>,
}

fn resolve_zero_ary_op(
    spec: &CompiledSpec,
    name: &str,
    kind: &str,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<OpId, String> {
    let Some(op_def) = spec.find_op(name) else {
        return Err(format!("{kind} `{name}` not found in specification"));
    };
    if !op_def.params.is_empty() {
        return Err(format!("{kind} `{name}` must take zero arguments"));
    }
    Ok(resolve_op(op_def.id))
}

fn effective_expr_level(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
) -> OpLevel {
    let mut lvl = eistla_ir::expr_level(spec, resolve_op, expr);
    if let HirExpr::OpCall { op, args, .. } = expr
        && args.is_empty()
    {
        lvl = lvl.max(spec.op(resolve_op(*op)).level);
    }
    lvl
}

/// Validates and resolves `.cfg` `SPECIFICATION`/`INIT`/`NEXT` and optional
/// `CONSTRAINT`/`ACTION_CONSTRAINT`/`VIEW`/`POSTCONDITION` operators.
///
/// # Errors
///
/// Returns a descriptive config error message if directives conflict or reference missing operators.
pub fn resolve_spec_directives(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<ResolvedSpec, String> {
    if cfg.alias.is_some() {
        return Err("ALIAS directive is not supported".to_owned());
    }
    if cfg.specification.is_some() && (cfg.init.is_some() || cfg.next.is_some()) {
        return Err("Cannot specify both SPECIFICATION and INIT/NEXT in config file".to_owned());
    }

    let (init_op, init_expr, next_op, next_expr, fairness, quantified_fairness) =
        if let Some(spec_name) = &cfg.specification {
            let spec_id = resolve_zero_ary_op(spec, spec_name, "SPECIFICATION", resolve_op)?;
            let decomp = eistla_ir::classify_spec_formula(spec, spec_id, resolve_op)?;
            if effective_expr_level(spec, resolve_op, &decomp.init) == OpLevel::Constant {
                return Err("The initial predicate cannot be a constant".to_owned());
            }
            let init_op = match &decomp.init {
                HirExpr::OpCall { op, args, .. } if args.is_empty() => Some(resolve_op(*op)),
                _ => None,
            };
            let next_op = match &decomp.next {
                HirExpr::OpCall { op, args, .. } if args.is_empty() => Some(resolve_op(*op)),
                _ => None,
            };
            (
                init_op,
                decomp.init,
                next_op,
                Some(decomp.next),
                decomp.fairness,
                decomp.quantified_fairness,
            )
        } else if let Some(init_name) = &cfg.init {
            let init_id = resolve_zero_ary_op(spec, init_name, "INIT", resolve_op)?;
            let init_expr = HirExpr::OpCall {
                op: init_id,
                args: Vec::new(),
                span: spec.op(init_id).span,
            };
            if effective_expr_level(spec, resolve_op, &init_expr) == OpLevel::Constant {
                return Err(format!(
                    "The initial predicate {init_name} cannot be a constant"
                ));
            }
            let (next_op, next_expr) = if let Some(next_name) = &cfg.next {
                let nid = resolve_zero_ary_op(spec, next_name, "NEXT", resolve_op)?;
                let nexpr = HirExpr::OpCall {
                    op: nid,
                    args: Vec::new(),
                    span: spec.op(nid).span,
                };
                if effective_expr_level(spec, resolve_op, &nexpr) == OpLevel::Constant {
                    return Err(format!(
                        "The next-state relation {next_name} cannot be a constant"
                    ));
                }
                (Some(nid), Some(nexpr))
            } else {
                (None, None)
            };
            (
                Some(init_id),
                init_expr,
                next_op,
                next_expr,
                Vec::new(),
                Vec::new(),
            )
        } else {
            return Err("Config file must specify either SPECIFICATION or INIT".to_owned());
        };

    let constraints = cfg
        .constraints
        .iter()
        .map(|n| resolve_zero_ary_op(spec, n, "CONSTRAINT", resolve_op))
        .collect::<Result<Vec<_>, _>>()?;
    let action_constraints = cfg
        .action_constraints
        .iter()
        .map(|n| resolve_zero_ary_op(spec, n, "ACTION_CONSTRAINT", resolve_op))
        .collect::<Result<Vec<_>, _>>()?;
    let view = cfg
        .view
        .as_deref()
        .map(|n| resolve_zero_ary_op(spec, n, "VIEW", resolve_op))
        .transpose()?;
    let postcondition = cfg
        .postcondition
        .as_deref()
        .map(|n| resolve_zero_ary_op(spec, n, "POSTCONDITION", resolve_op))
        .transpose()?;

    Ok(ResolvedSpec {
        init_op,
        init_expr,
        next_op,
        next_expr,
        fairness,
        quantified_fairness,
        constraints,
        action_constraints,
        view,
        postcondition,
    })
}

/// Evaluates `Init` through `eval.generate_init` when it is a named 0-ary operator
/// (allowing compiled evaluators to run natively), or via `HirEvaluator` otherwise.
///
/// # Errors
///
/// Returns [`EvalError`] if initial state generation fails.
pub fn generate_init_dispatch(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
) -> EvalResult<Vec<State>> {
    if let Some(init_op) = resolved.init_op {
        eval.generate_init(ctx, init_op)
    } else {
        let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
        hir.generate_init_expr(ctx, &resolved.init_expr)
    }
}

/// Evaluates `Next` through `eval.generate_next` when it is a named 0-ary operator
/// (allowing compiled evaluators to run natively), or via `HirEvaluator` otherwise.
///
/// # Errors
///
/// Returns [`EvalError`] if transition generation fails.
pub fn generate_next_dispatch(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    state: &State,
) -> EvalResult<Vec<Transition>> {
    if let Some(next_op) = resolved.next_op {
        eval.generate_next(ctx, next_op, state)
    } else if let Some(next_expr) = &resolved.next_expr {
        let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
        hir.generate_next_expr(ctx, next_expr, state)
    } else {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn runtime_push_local_def_disables_memoize_in_prime() {
        let def = LocalOpDef {
            local: LocalId(0),
            name: "t".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(1),
            span: Span::default(),
        };
        let mut locals_prime = Vec::new();
        HirEvaluator::push_local_def(&def, true, &mut locals_prime);
        match &locals_prime[0].1 {
            LocalBinding::Lazy(t) => assert!(!t.memoize, "in_prime must disable memoize"),
            _ => panic!("expected Lazy binding"),
        }
        let mut locals_unprimed = Vec::new();
        HirEvaluator::push_local_def(&def, false, &mut locals_unprimed);
        match &locals_unprimed[0].1 {
            LocalBinding::Lazy(t) => assert!(t.memoize, "non-prime must allow memoize"),
            _ => panic!("expected Lazy binding"),
        }
    }
}
