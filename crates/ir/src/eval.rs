//! Evaluation errors, runtime context trait, evaluator trait, run configuration,
//! and model-checking outcomes.

use std::fmt::{self, Write as _};
use std::path::PathBuf;

use crate::cfg::CfgFile;
use crate::hir::{CompiledSpec, ExceptStep, HirExpr, LocalOpDef, OpBody, OpLevel};
use crate::intern::{ConstId, ExternId, InternTable, OpId, Span};
use crate::value::{Perm, State, Value};

/// Specific cause of a TLA+ evaluation failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalErrorKind {
    AssertFailed { message: String },
    TypeError { message: String },
    EvalFailure { message: String },
    UnsupportedTemporal { message: String },
    UnboundVar { var: String },
    InfiniteSet { message: String },
    DivisionByZero,
    ConfigError { message: String },
    IndexOutOfBounds { index: i64, len: usize },
}

/// Boxed payload of [`EvalError`] so `Result<T, EvalError>` remains pointer-sized on hot paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalErrorData {
    pub kind: EvalErrorKind,
    pub span: Span,
    pub frames: Vec<(String, Span)>,
}

/// Evaluation error with source span and call stack frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError(Box<EvalErrorData>);

const _: () = assert!(size_of::<EvalError>() == size_of::<usize>());

impl std::ops::Deref for EvalError {
    type Target = EvalErrorData;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for EvalError {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl EvalError {
    /// Creates an evaluation error at `span`.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn new(kind: EvalErrorKind, span: Span) -> Self {
        Self(Box::new(EvalErrorData {
            kind,
            span,
            frames: Vec::new(),
        }))
    }

    /// Attaches a calling operator stack frame to the error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn with_frame(mut self, name: impl Into<String>, span: Span) -> Self {
        self.0.frames.push((name.into(), span));
        self
    }

    /// Formats a human-readable message compatible with TLC error reporting.
    #[must_use]
    pub fn message(&self) -> String {
        match &self.kind {
            EvalErrorKind::AssertFailed { message } => format!(
                "The first argument of Assert evaluated to FALSE; the second argument was:\n{message}"
            ),
            EvalErrorKind::TypeError { message }
            | EvalErrorKind::EvalFailure { message }
            | EvalErrorKind::UnsupportedTemporal { message }
            | EvalErrorKind::InfiniteSet { message }
            | EvalErrorKind::ConfigError { message } => message.clone(),
            EvalErrorKind::UnboundVar { var } => {
                format!("Variable {var} is not assigned a value")
            }
            EvalErrorKind::DivisionByZero => "Attempted integer division by zero".to_owned(),
            EvalErrorKind::IndexOutOfBounds { index, len } => {
                format!("Sequence index {index} out of bounds for length {len}")
            }
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for EvalError {}

/// Result type for TLA+ evaluation.
pub type EvalResult<T> = Result<T, EvalError>;

/// A single successor state produced by `Next` alongside an optional action span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub action_name: Option<String>,
    pub span: Option<Span>,
    pub state: State,
}

/// One state in a reconstructed counterexample trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceState {
    pub action_label: String,
    pub state: State,
}

/// Execution mode requested by CLI flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    Check,
    Simulate { traces: usize, depth: usize },
}

/// Multi-node distributed BFS cluster configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterConfig {
    pub nodes: Vec<String>,
    pub node_id: usize,
    pub batch_size: usize,
}

/// Parsed checker run configuration.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub mode: RunMode,
    pub workers: usize,
    pub seed: u64,
    pub fp_index: usize,
    pub check_deadlock: bool,
    pub tool_mode: bool,
    pub lncheck: String,
    pub cluster: Option<ClusterConfig>,
    pub work_dir: PathBuf,
    pub config_path: PathBuf,
    pub root_module: String,
}

/// Model-checking statistics printed on completion or violation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckStats {
    pub states_generated: u64,
    pub distinct_states: u64,
    pub queue_left: usize,
    pub max_depth: usize,
    pub states_checked: u64,
    pub duration_ms: u64,
}

/// Specific violation discovered while checking a specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    AssumptionFalse {
        span: Span,
    },
    AssumptionEvalError {
        span: Span,
        message: String,
    },
    Deadlock {
        trace: Vec<TraceState>,
    },
    Invariant {
        name: String,
        in_init: bool,
        trace: Vec<TraceState>,
    },
    ActionProperty {
        label: String,
        span: Option<Span>,
        in_init: bool,
        trace: Vec<TraceState>,
    },
    Temporal {
        names: Vec<String>,
        trace: Vec<TraceState>,
        loop_start: Option<usize>,
    },
    AssertFailure {
        exit_code: i32,
        message: String,
        trace: Vec<TraceState>,
        in_init: bool,
    },
    EvalFailure {
        exit_code: i32,
        message: String,
        trace: Vec<TraceState>,
    },
}

/// Overall checker run result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckOutcome {
    Success(CheckStats),
    Violated(Violation, CheckStats),
    ConfigError(String),
    ParseError(String),
}

/// Runtime evaluation context providing interned strings/atoms, `.cfg` constant
/// bindings, operator overrides, constant caching, and deterministic RNG.
pub trait EvalContext: Send + Sync {
    /// Returns the shared interning table.
    fn intern(&self) -> &InternTable;

    /// Returns the loaded configuration file.
    fn cfg(&self) -> &CfgFile;

    /// Resolves any `.cfg` `lhs <- rhs` override for `op`, returning `op` itself
    /// when not overridden.
    fn resolve_op(&self, op: OpId) -> OpId;

    /// Returns the bound value of `CONSTANT` `cid`, if assigned via `C = V`.
    fn const_value(&self, cid: ConstId) -> Option<&Value>;

    /// Returns the bound value of an external symbol `eid` (e.g. from `TraceData`).
    fn extern_value(&self, eid: ExternId) -> Option<&Value>;

    /// Returns a cached zero-ary constant-level operator value if precomputed.
    fn cached_const_op(&self, op: OpId) -> Option<&Value>;

    /// Returns the active symmetry permutations (already closed under subgroup
    /// composition), empty if no `SYMMETRY` directive is active.
    fn symmetry_perms(&self) -> &[Perm];

    /// Computes the canonical 128-bit fingerprint of `state` under active `SYMMETRY`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if fingerprinting fails.
    fn canonical_fp128(&self, state: &State) -> EvalResult<u128>;

    /// Draws an element deterministically/pseudo-randomly from `items` for
    /// `RandomElement(S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] if `items` is empty.
    fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value>;

    /// Returns `true` if operator `op` (after applying `.cfg` overrides transitively)
    /// evaluates strictly at constant level (`== OpLevel::Constant`).
    fn op_is_const(&self, spec: &CompiledSpec, op: OpId) -> bool {
        expr_level(
            spec,
            &|id| self.resolve_op(id),
            &HirExpr::OpCall {
                op,
                args: Vec::new(),
                span: Span::default(),
            },
        ) == OpLevel::Constant
    }

    /// Returns `true` if operator `op` (after applying `.cfg` overrides transitively)
    /// evaluates at constant or state level (`<= OpLevel::State`).
    fn op_is_state_or_const(&self, spec: &CompiledSpec, op: OpId) -> bool {
        expr_level(
            spec,
            &|id| self.resolve_op(id),
            &HirExpr::OpCall {
                op,
                args: Vec::new(),
                span: Span::default(),
            },
        ) <= OpLevel::State
    }
}

/// Decomposed `SPECIFICATION` formula (`Init /\ [][Next]_vars /\ WF/SF...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecDecomposition {
    pub init: HirExpr,
    pub next: HirExpr,
    pub vars: HirExpr,
    pub fairness: Vec<(bool, HirExpr, HirExpr)>,
    pub quantified_fairness: Vec<HirExpr>,
}

/// Action property `[][A]_v` extracted from a `.cfg` `PROPERTY` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionPropCheck {
    pub prop_name: String,
    pub display_label: String,
    pub span: Option<Span>,
    pub action: HirExpr,
    pub vars: HirExpr,
    /// Optional compiled `(owner_op_id, index_within_owner_op)` identifying a compiled box helper.
    pub compiled_target: Option<(OpId, u16)>,
}

/// Classified safety, action, and temporal properties from a `.cfg` file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PropertyChecks {
    pub const_invariants: Vec<(String, OpId)>,
    pub const_properties: Vec<(String, OpId)>,
    pub invariants: Vec<(String, OpId)>,
    pub box_invariants: Vec<(String, HirExpr, Span)>,
    pub box_invariant_targets: Vec<Option<(OpId, u16)>>,
    pub init_checks: Vec<(String, HirExpr, Span)>,
    pub action_props: Vec<ActionPropCheck>,
    pub liveness: Vec<(String, OpId)>,
    pub liveness_exprs: Vec<(String, HirExpr)>,
}

/// Collects all top-level (conjunctive) `BoxAction` and `Always` AST nodes within a single
/// operator body in deterministic left-to-right traversal order.
pub fn collect_op_box_nodes<'a>(
    body: &'a HirExpr,
    out_actions: &mut Vec<&'a HirExpr>,
    out_box_invs: &mut Vec<&'a HirExpr>,
) {
    match body {
        HirExpr::And(items, _) => {
            for item in items {
                collect_op_box_nodes(item, out_actions, out_box_invs);
            }
        }
        HirExpr::BoxAction { .. } => out_actions.push(body),
        HirExpr::Always(..) => out_box_invs.push(body),
        _ => {}
    }
}

fn unwrap_zero_ary_op(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    depth: usize,
) -> HirExpr {
    if depth > 64 {
        return expr.clone();
    }
    if let HirExpr::OpCall { op, args, .. } = expr
        && args.is_empty()
    {
        let resolved = resolve_op(*op);
        if let OpBody::Expr(inner) = &spec.op(resolved).body {
            return unwrap_zero_ary_op(spec, resolve_op, inner, depth + 1);
        }
    }
    expr.clone()
}

fn max_slice_level(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    items: &[HirExpr],
    visiting: &mut [bool],
    memo: &mut [Option<OpLevel>],
) -> (OpLevel, bool) {
    let mut best = OpLevel::Constant;
    let mut hit_cycle = false;
    for a in items {
        let (lvl, c) = expr_level_rec(spec, resolve_op, a, visiting, memo);
        best = best.max(lvl);
        hit_cycle |= c;
    }
    (best, hit_cycle)
}

/// Returns the transitive semantic level of `expr` inside `spec`, resolving `.cfg` overrides.
#[must_use]
pub fn expr_level(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
) -> OpLevel {
    let mut visiting = vec![false; spec.ops.len()];
    let mut memo = vec![None; spec.ops.len()];
    expr_level_rec(spec, resolve_op, expr, &mut visiting, &mut memo).0
}

#[allow(clippy::too_many_lines)]
fn expr_level_rec(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    visiting: &mut [bool],
    memo: &mut [Option<OpLevel>],
) -> (OpLevel, bool) {
    match expr {
        HirExpr::Bool(_)
        | HirExpr::Int(_)
        | HirExpr::Str(_)
        | HirExpr::BuiltinSet(_)
        | HirExpr::LocalVar { .. } => (OpLevel::Constant, false),
        HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
            let target = resolve_op(*op);
            op_def_level(spec, resolve_op, target, visiting, memo)
        }
        HirExpr::StateVar { .. } | HirExpr::Enabled(_, _) => (OpLevel::State, false),
        HirExpr::Prime(_, _) | HirExpr::Unchanged(_, _) => (OpLevel::Action, false),
        HirExpr::Always(_, _)
        | HirExpr::Eventually(_, _)
        | HirExpr::LeadsTo(_, _, _)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => (OpLevel::Temporal, false),
        HirExpr::OpCall { op, args, .. } => {
            let target = resolve_op(*op);
            let (op_lvl, mut cyc) = op_def_level(spec, resolve_op, target, visiting, memo);
            let (arg_lvl, acyc) = max_slice_level(spec, resolve_op, args, visiting, memo);
            cyc |= acyc;
            (op_lvl.max(arg_lvl), cyc)
        }
        HirExpr::LocalCall { args, .. }
        | HirExpr::Builtin { args, .. }
        | HirExpr::And(args, _)
        | HirExpr::Or(args, _)
        | HirExpr::SetEnum(args, _)
        | HirExpr::Cross(args, _)
        | HirExpr::Tuple(args, _) => max_slice_level(spec, resolve_op, args, visiting, memo),
        HirExpr::Lambda { body, .. }
        | HirExpr::UnaryOp { expr: body, .. }
        | HirExpr::Not(body, _)
        | HirExpr::Subset(body, _)
        | HirExpr::BigUnion(body, _)
        | HirExpr::Domain(body, _)
        | HirExpr::FieldAccess { record: body, .. } => {
            expr_level_rec(spec, resolve_op, body, visiting, memo)
        }
        HirExpr::Implies(a, b, _)
        | HirExpr::Iff(a, b, _)
        | HirExpr::BinOp { lhs: a, rhs: b, .. }
        | HirExpr::FuncSet {
            domain: a,
            codomain: b,
            ..
        } => {
            let (la, ca) = expr_level_rec(spec, resolve_op, a, visiting, memo);
            let (lb, cb) = expr_level_rec(spec, resolve_op, b, visiting, memo);
            (la.max(lb), ca | cb)
        }
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            let (lc, cc) = expr_level_rec(spec, resolve_op, cond, visiting, memo);
            let (lt, ct) = expr_level_rec(spec, resolve_op, then_br, visiting, memo);
            let (le, ce) = expr_level_rec(spec, resolve_op, else_br, visiting, memo);
            (lc.max(lt).max(le), cc | ct | ce)
        }
        HirExpr::Case { arms, other, .. } => {
            let mut best = OpLevel::Constant;
            let mut cyc = false;
            for (c, b) in arms {
                let (lc, cc) = expr_level_rec(spec, resolve_op, c, visiting, memo);
                let (lb, cb) = expr_level_rec(spec, resolve_op, b, visiting, memo);
                best = best.max(lc).max(lb);
                cyc |= cc | cb;
            }
            if let Some(o) = other {
                let (lo, co) = expr_level_rec(spec, resolve_op, o, visiting, memo);
                best = best.max(lo);
                cyc |= co;
            }
            (best, cyc)
        }
        HirExpr::Let { defs, body, .. } => {
            let (mut best, mut cyc) = expr_level_rec(spec, resolve_op, body, visiting, memo);
            for d in defs {
                let (ld, cd) = expr_level_rec(spec, resolve_op, &d.body, visiting, memo);
                best = best.max(ld);
                cyc |= cd;
            }
            (best, cyc)
        }
        HirExpr::Forall { binders, body, .. }
        | HirExpr::Exists { binders, body, .. }
        | HirExpr::SetMap {
            binders,
            expr: body,
            ..
        }
        | HirExpr::FuncCtor { binders, body, .. } => {
            let (mut best, mut cyc) = expr_level_rec(spec, resolve_op, body, visiting, memo);
            for b in binders {
                let (lb, cb) = expr_level_rec(spec, resolve_op, &b.set, visiting, memo);
                best = best.max(lb);
                cyc |= cb;
            }
            (best, cyc)
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            let (ls, cs) = expr_level_rec(spec, resolve_op, &binder.set, visiting, memo);
            let (lb, cb) = expr_level_rec(spec, resolve_op, body, visiting, memo);
            (ls.max(lb), cs | cb)
        }
        HirExpr::FuncApp { func, args, .. } => {
            let (lf, cf) = expr_level_rec(spec, resolve_op, func, visiting, memo);
            let (la, ca) = max_slice_level(spec, resolve_op, args, visiting, memo);
            (lf.max(la), cf | ca)
        }
        HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) => {
            let mut best = OpLevel::Constant;
            let mut cyc = false;
            for (_, e) in fields {
                let (le, ce) = expr_level_rec(spec, resolve_op, e, visiting, memo);
                best = best.max(le);
                cyc |= ce;
            }
            (best, cyc)
        }
        HirExpr::Except { base, updates, .. } => {
            let (mut best, mut cyc) = expr_level_rec(spec, resolve_op, base, visiting, memo);
            for u in updates {
                let (lu, cu) = expr_level_rec(spec, resolve_op, &u.value, visiting, memo);
                best = best.max(lu);
                cyc |= cu;
                for step in &u.path {
                    if let ExceptStep::Index(es) = step {
                        let (le, ce) = max_slice_level(spec, resolve_op, es, visiting, memo);
                        best = best.max(le);
                        cyc |= ce;
                    }
                }
            }
            (best, cyc)
        }
    }
}

fn op_def_level(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    target: OpId,
    visiting: &mut [bool],
    memo: &mut [Option<OpLevel>],
) -> (OpLevel, bool) {
    let tidx = usize::from(target.0);
    if tidx < visiting.len() {
        match &spec.ops[tidx].body {
            OpBody::Constant(_) | OpBody::Extern(_) => (OpLevel::Constant, false),
            OpBody::Expr(body) => {
                if let Some(cached) = memo[tidx] {
                    (cached, false)
                } else if visiting[tidx] {
                    (OpLevel::Constant, true)
                } else {
                    visiting[tidx] = true;
                    let (blvl, bcyc) = expr_level_rec(spec, resolve_op, body, visiting, memo);
                    visiting[tidx] = false;
                    if !bcyc {
                        memo[tidx] = Some(blvl);
                    }
                    (blvl, bcyc)
                }
            }
        }
    } else {
        (spec.op(target).level, false)
    }
}

fn is_fairness_formula(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    let_defs: &[&[LocalOpDef]],
    depth: usize,
) -> bool {
    if depth > 64 {
        return false;
    }
    match expr {
        HirExpr::WeakFairness { .. } | HirExpr::StrongFairness { .. } => true,
        HirExpr::And(items, _) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|it| is_fairness_formula(spec, resolve_op, it, let_defs, depth + 1))
        }
        HirExpr::Forall { body, .. } => {
            is_fairness_formula(spec, resolve_op, body, let_defs, depth + 1)
        }
        HirExpr::Let { defs, body, .. } => {
            let mut next_defs = let_defs.to_vec();
            next_defs.push(defs.as_slice());
            is_fairness_formula(spec, resolve_op, body, &next_defs, depth + 1)
        }
        HirExpr::OpCall { op, .. } => {
            let resolved = resolve_op(*op);
            match &spec.op(resolved).body {
                OpBody::Expr(inner) => is_fairness_formula(spec, resolve_op, inner, &[], depth + 1),
                _ => false,
            }
        }
        HirExpr::LocalVar { local, .. } | HirExpr::LocalCall { local, .. } => {
            for (idx, frame) in let_defs.iter().enumerate().rev() {
                if let Some(def) = frame.iter().find(|d| d.local == *local) {
                    return is_fairness_formula(
                        spec,
                        resolve_op,
                        &def.body,
                        &let_defs[..=idx],
                        depth + 1,
                    );
                }
            }
            false
        }
        _ => false,
    }
}

fn collect_spec_parts(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    init_parts: &mut Vec<HirExpr>,
    next_box: &mut Option<(HirExpr, HirExpr)>,
    fairness: &mut Vec<(bool, HirExpr, HirExpr)>,
    quantified_fairness: &mut Vec<HirExpr>,
) -> Result<(), String> {
    let unwrapped = unwrap_zero_ary_op(spec, resolve_op, expr, 0);
    match &unwrapped {
        HirExpr::And(items, _) => {
            for item in items {
                collect_spec_parts(
                    spec,
                    resolve_op,
                    item,
                    init_parts,
                    next_box,
                    fairness,
                    quantified_fairness,
                )?;
            }
        }
        HirExpr::BoxAction { action, vars, .. } => {
            if next_box.is_some() {
                return Err("SPECIFICATION contains multiple [][Next]_v actions".to_owned());
            }
            *next_box = Some((*action.clone(), *vars.clone()));
        }
        HirExpr::WeakFairness { vars, action, .. } => {
            fairness.push((false, *vars.clone(), *action.clone()));
        }
        HirExpr::StrongFairness { vars, action, .. } => {
            fairness.push((true, *vars.clone(), *action.clone()));
        }
        HirExpr::Forall { .. } | HirExpr::Let { .. } | HirExpr::OpCall { .. }
            if is_fairness_formula(spec, resolve_op, &unwrapped, &[], 0) =>
        {
            quantified_fairness.push(unwrapped);
        }
        _ => {
            init_parts.push(expr.clone());
        }
    }
    Ok(())
}

/// Decomposes a `SPECIFICATION` formula into `Init`, `Next`, stutter vars, and fairness.
///
/// # Errors
///
/// Returns a descriptive config error string if the formula does not contain
/// `Init /\ [][Next]_v`.
pub fn classify_spec_formula(
    spec: &CompiledSpec,
    spec_op: OpId,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<SpecDecomposition, String> {
    let mut init_parts = Vec::new();
    let mut next_box: Option<(HirExpr, HirExpr)> = None;
    let mut fairness = Vec::new();
    let mut quantified_fairness = Vec::new();

    let root = HirExpr::OpCall {
        op: spec_op,
        args: Vec::new(),
        span: spec.op(spec_op).span,
    };
    collect_spec_parts(
        spec,
        resolve_op,
        &root,
        &mut init_parts,
        &mut next_box,
        &mut fairness,
        &mut quantified_fairness,
    )?;
    let Some((next, vars)) = next_box else {
        return Err(format!(
            "SPECIFICATION {} is missing a [][Next]_vars action formula",
            spec.op(spec_op).name
        ));
    };
    let init = match init_parts.len() {
        0 => HirExpr::Bool(true),
        1 => init_parts.remove(0),
        _ => HirExpr::And(init_parts, spec.op(spec_op).span),
    };
    Ok(SpecDecomposition {
        init,
        next,
        vars,
        fairness,
        quantified_fairness,
    })
}

/// Classifies all `.cfg` `INVARIANTS` and `PROPERTIES` into state invariants,
/// box invariants, initial checks, action properties, and liveness formulas.
///
/// # Errors
///
/// Returns an error message if a named invariant or property is missing or has non-zero arity.
pub fn classify_cfg_checks(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<PropertyChecks, String> {
    let mut checks = PropertyChecks::default();
    for inv_name in &cfg.invariants {
        let Some(op_def) = spec.find_op(inv_name) else {
            return Err(format!("Invariant {inv_name} not found in specification"));
        };
        if !op_def.params.is_empty() {
            return Err(format!("Invariant {inv_name} must take zero arguments"));
        }
        let op_id = resolve_op(op_def.id);
        let root = HirExpr::OpCall {
            op: op_id,
            args: Vec::new(),
            span: op_def.span,
        };
        if expr_level(spec, resolve_op, &root).max(spec.op(op_id).level) == OpLevel::Constant {
            checks.const_invariants.push((inv_name.clone(), op_id));
        } else {
            checks.invariants.push((inv_name.clone(), op_id));
        }
    }

    for prop_name in &cfg.properties {
        let Some(op_def) = spec.find_op(prop_name) else {
            return Err(format!("Property {prop_name} not found in specification"));
        };
        if !op_def.params.is_empty() {
            return Err(format!("Property {prop_name} must take zero arguments"));
        }
        let op_id = resolve_op(op_def.id);
        let root = HirExpr::OpCall {
            op: op_id,
            args: Vec::new(),
            span: op_def.span,
        };
        if expr_level(spec, resolve_op, &root).max(spec.op(op_id).level) == OpLevel::Constant {
            checks.const_properties.push((prop_name.clone(), op_id));
            continue;
        }
        let mut act_cnt = 0usize;
        let mut inv_cnt = 0usize;
        classify_property_expr(
            spec,
            resolve_op,
            prop_name,
            op_id,
            op_id,
            &mut act_cnt,
            &mut inv_cnt,
            &root,
            true,
            &mut checks,
        )?;
    }

    Ok(checks)
}

fn unwrap_property_expr(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    mut owner_op: OpId,
) -> (HirExpr, OpId, usize) {
    let mut unwrapped = expr.clone();
    let mut depth = 0usize;
    while depth <= 64 {
        if let HirExpr::OpCall { op, args, .. } = &unwrapped
            && args.is_empty()
        {
            let resolved = resolve_op(*op);
            if let OpBody::Expr(inner) = &spec.op(resolved).body {
                owner_op = resolved;
                unwrapped = inner.clone();
                depth += 1;
                continue;
            }
        }
        break;
    }
    (unwrapped, owner_op, depth)
}

#[allow(clippy::too_many_arguments)]
fn classify_property_expr(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    prop_name: &str,
    root_op: OpId,
    owner_op: OpId,
    act_cnt: &mut usize,
    inv_cnt: &mut usize,
    expr: &HirExpr,
    is_top_level: bool,
    checks: &mut PropertyChecks,
) -> Result<(), String> {
    let (unwrapped, owner_op, depth) = unwrap_property_expr(spec, resolve_op, expr, owner_op);
    let mut local_act = 0usize;
    let mut local_inv = 0usize;
    let (cur_act, cur_inv) = if depth > 0 {
        (&mut local_act, &mut local_inv)
    } else {
        (act_cnt, inv_cnt)
    };

    match &unwrapped {
        HirExpr::Always(inner, span) => {
            let sub_idx = u16::try_from(*cur_inv).ok();
            *cur_inv += 1;
            if expr_level(spec, resolve_op, inner) <= OpLevel::State {
                if is_top_level {
                    checks
                        .box_invariants
                        .push((prop_name.to_owned(), *inner.clone(), *span));
                } else {
                    checks.box_invariants.push((
                        span.format_tlc(&spec.module_names),
                        *inner.clone(),
                        *span,
                    ));
                }
                checks
                    .box_invariant_targets
                    .push(sub_idx.map(|idx| (owner_op, idx)));
            } else {
                if !checks.liveness.iter().any(|(_, id)| *id == root_op) {
                    checks.liveness.push((prop_name.to_owned(), root_op));
                }
                checks
                    .liveness_exprs
                    .push((prop_name.to_owned(), unwrapped));
            }
        }
        HirExpr::BoxAction { action, vars, span } => {
            let sub_idx = u16::try_from(*cur_act).ok();
            *cur_act += 1;
            let display_label = if is_top_level {
                prop_name.to_owned()
            } else {
                span.format_tlc(&spec.module_names)
            };
            checks.action_props.push(ActionPropCheck {
                prop_name: prop_name.to_owned(),
                display_label,
                span: Some(*span),
                action: *action.clone(),
                vars: *vars.clone(),
                compiled_target: sub_idx.map(|idx| (owner_op, idx)),
            });
        }
        HirExpr::And(items, _) => {
            for item in items {
                classify_property_expr(
                    spec, resolve_op, prop_name, root_op, owner_op, cur_act, cur_inv, item, false,
                    checks,
                )?;
            }
        }
        _ => {
            let lvl = expr_level(spec, resolve_op, &unwrapped);
            if lvl <= OpLevel::State {
                let sp = unwrapped.span().unwrap_or_else(|| spec.op(root_op).span);
                checks
                    .init_checks
                    .push((prop_name.to_owned(), unwrapped, sp));
            } else if lvl == OpLevel::Action {
                let label = if is_top_level {
                    prop_name.to_owned()
                } else {
                    unwrapped.span().map_or_else(
                        || prop_name.to_owned(),
                        |sp| sp.format_tlc(&spec.module_names),
                    )
                };
                return Err(format!("The property {label} is not correctly defined."));
            } else {
                if !checks.liveness.iter().any(|(_, id)| *id == root_op) {
                    checks.liveness.push((prop_name.to_owned(), root_op));
                }
                checks
                    .liveness_exprs
                    .push((prop_name.to_owned(), unwrapped));
            }
        }
    }
    Ok(())
}

/// Evaluates `[][A]_v` on a `(state, next_state)` transition pair: `A \/ (v' = v)`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating `A` or `v` fails.
pub fn eval_box_action_check(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    check: &ActionPropCheck,
    state: &State,
    next_state: &State,
) -> EvalResult<bool> {
    if eval.eval_action_bool(ctx, &check.action, state, next_state)? {
        return Ok(true);
    }
    let next_partial: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
    let v_cur = eval.eval_hir(ctx, &check.vars, &state.0, Some(&next_partial), false)?;
    let v_nxt = eval.eval_hir(ctx, &check.vars, &state.0, Some(&next_partial), true)?;
    v_cur.tla_eq(&v_nxt, check.vars.span().unwrap_or_default())
}

/// Evaluates constant-level `INVARIANTS` and `PROPERTIES` prior to initial-state
/// generation, matching TLC's exit `151` (`The invariant/property of <Name> is equal to FALSE`)
/// and `75` runtime error semantics.
#[must_use]
pub fn eval_constant_checks(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    duration_ms: u64,
) -> Option<CheckOutcome> {
    let stats = CheckStats {
        duration_ms,
        ..CheckStats::default()
    };
    let eval_group = |items: &[(String, OpId)], kind: &str| -> Option<CheckOutcome> {
        for (name, op) in items {
            match eval.eval_op(ctx, *op, &[], None, false, &[]) {
                Ok(Value::Bool(true)) => {}
                Ok(Value::Bool(false)) => {
                    return Some(CheckOutcome::ConfigError(format!(
                        "The {kind} of {name} is equal to FALSE"
                    )));
                }
                Ok(_) => {
                    return Some(CheckOutcome::Violated(
                        Violation::EvalFailure {
                            exit_code: 75,
                            message: format!(
                                "TLC expected a boolean value, but did not find one while evaluating {kind} {name}"
                            ),
                            trace: Vec::new(),
                        },
                        stats.clone(),
                    ));
                }
                Err(err) => {
                    if matches!(err.kind, EvalErrorKind::ConfigError { .. }) {
                        return Some(CheckOutcome::ConfigError(err.message()));
                    }
                    let violation = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                        Violation::AssertFailure {
                            exit_code: 75,
                            message: err.message(),
                            trace: Vec::new(),
                            in_init: true,
                        }
                    } else {
                        Violation::EvalFailure {
                            exit_code: 75,
                            message: err.message(),
                            trace: Vec::new(),
                        }
                    };
                    return Some(CheckOutcome::Violated(violation, stats.clone()));
                }
            }
        }
        None
    };

    eval_group(&checks.const_invariants, "invariant")
        .or_else(|| eval_group(&checks.const_properties, "property"))
}

/// Formats a counterexample trace in TLC's state-by-state output format.
#[must_use]
pub fn format_trace(
    trace: &[TraceState],
    vars: &[crate::hir::VarDecl],
    intern: &InternTable,
) -> String {
    let mut out = String::new();
    for (idx, step) in trace.iter().enumerate() {
        let num = idx + 1;
        let _ = writeln!(out, "State {num}: <{}>", step.action_label);
        if vars.len() == 1 {
            let _ = writeln!(
                out,
                "{} = {}",
                vars[0].name,
                step.state.0[0].format_tla(intern)
            );
        } else {
            for (v_idx, var) in vars.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "/\\ {} = {}",
                    var.name,
                    step.state.0[v_idx].format_tla(intern)
                );
            }
        }
        out.push('\n');
    }
    out
}

/// Specification evaluator implemented by both the HIR interpreter and the
/// generated native Rust checker per root module graph.
pub trait SpecEvaluator: Send + Sync {
    /// Returns the compiled specification metadata and HIR.
    fn spec(&self) -> &CompiledSpec;

    /// Evaluates operator `op` with `args` against `state` and optional `next_state`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    fn eval_op(
        &self,
        ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        args: &[Value],
    ) -> EvalResult<Value>;

    /// Evaluates an arbitrary HIR expression with empty local bindings.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value>;

    /// Evaluates an `ASSUME` at index `idx` in `spec().assumes`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating the assumption fails.
    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool>;

    /// Generates all initial states satisfying the `Init` operator `init_op`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if computing initial states fails.
    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>>;

    /// Generates all initial states satisfying an arbitrary `Init` HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `expr` fails or requires an HIR-capable evaluator.
    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_init(ctx, ctx.resolve_op(*op));
        }
        Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: "Evaluator does not support inline Init expressions".to_owned(),
            },
            Span::default(),
        ))
    }

    /// Generates all successor transitions from `state` under `Next` operator `next_op`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if computing successors fails or hits an `Assert`.
    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>>;

    /// Generates all successor transitions from `state` for an arbitrary `Next` HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `expr` fails or requires an HIR-capable evaluator.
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
        Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: "Evaluator does not support inline Next expressions".to_owned(),
            },
            Span::default(),
        ))
    }

    /// Checks `ENABLED action` in `state` for an operator `action_op` or HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `ENABLED` fails.
    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool>;

    /// Evaluates an action expression (such as `[][A]_v` body `A`) on a `(state, next_state)` pair.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating the action expression fails.
    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{OpDef, VarDecl};
    use crate::intern::{ModuleId, VarId};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn expr_level_resolves_const_opref_overrides_and_cycles() {
        let span = Span::default();
        let spec = CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span,
            }],
            constants: vec![crate::hir::ConstDecl {
                id: ConstId(0),
                op_id: OpId(0),
                name: "C".to_owned(),
                span,
            }],
            declared_atoms: Vec::new(),
            ops: vec![
                OpDef {
                    id: OpId(0),
                    name: "C".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::Constant,
                    span,
                    body: OpBody::Constant(ConstId(0)),
                    overridable: true,
                },
                OpDef {
                    id: OpId(1),
                    name: "StateOp".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::State,
                    span,
                    body: OpBody::Expr(HirExpr::StateVar {
                        var: VarId(0),
                        span,
                    }),
                    overridable: false,
                },
                OpDef {
                    id: OpId(2),
                    name: "ActionOp".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::Action,
                    span,
                    body: OpBody::Expr(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span,
                        }),
                        span,
                    )),
                    overridable: false,
                },
                OpDef {
                    id: OpId(3),
                    name: "RecState".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: true,
                    level: OpLevel::State,
                    span,
                    body: OpBody::Expr(HirExpr::If {
                        cond: Box::new(HirExpr::Const {
                            op: OpId(0),
                            cid: ConstId(0),
                            span,
                        }),
                        then_br: Box::new(HirExpr::OpCall {
                            op: OpId(3),
                            args: Vec::new(),
                            span,
                        }),
                        else_br: Box::new(HirExpr::OpRef { op: OpId(1), span }),
                        span,
                    }),
                    overridable: false,
                },
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };

        let no_override = |id: OpId| id;
        let const_expr = HirExpr::Const {
            op: OpId(0),
            cid: ConstId(0),
            span,
        };
        let opref_const = HirExpr::OpRef { op: OpId(0), span };
        let opref_state = HirExpr::OpRef { op: OpId(1), span };
        let opref_action = HirExpr::OpRef { op: OpId(2), span };
        let rec_call = HirExpr::OpCall {
            op: OpId(3),
            args: Vec::new(),
            span,
        };

        // Without override: Const stays Constant while OpRef resolves referenced definition level.
        assert_eq!(
            expr_level(&spec, &no_override, &const_expr),
            OpLevel::Constant
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_const),
            OpLevel::Constant
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_state),
            OpLevel::State
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_action),
            OpLevel::Action
        );
        assert_eq!(expr_level(&spec, &no_override, &rec_call), OpLevel::State);

        // With `.cfg` override C <- StateOp: both Const and OpRef inherit StateOp's State level,
        // and overriding C <- ActionOp promotes them to Action (mutating resolve_op breaks this).
        let override_to_state = |id: OpId| if id == OpId(0) { OpId(1) } else { id };
        assert_eq!(
            expr_level(&spec, &override_to_state, &const_expr),
            OpLevel::State
        );
        assert_eq!(
            expr_level(&spec, &override_to_state, &opref_const),
            OpLevel::State
        );

        let override_to_action = |id: OpId| if id == OpId(0) { OpId(2) } else { id };
        assert_eq!(
            expr_level(&spec, &override_to_action, &const_expr),
            OpLevel::Action
        );
        assert_eq!(
            expr_level(&spec, &override_to_action, &rec_call),
            OpLevel::Action
        );
    }

    #[test]
    fn classify_spec_separates_quantified_fairness_from_init() {
        use crate::{BinOp, Binder, BinderPattern, LocalId};
        let span = Span::default();
        let x_var = HirExpr::StateVar {
            var: VarId(0),
            span,
        };
        let state_forall = HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], span)),
                span,
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span,
                }),
                span,
            }),
            span,
        };
        let fair_forall = HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(1), HirExpr::Int(2)],
                    span,
                )),
                span,
            }],
            body: Box::new(HirExpr::WeakFairness {
                vars: Box::new(x_var.clone()),
                action: Box::new(HirExpr::Prime(Box::new(x_var.clone()), span)),
                span,
            }),
            span,
        };
        let spec_body = HirExpr::And(
            vec![
                state_forall.clone(),
                HirExpr::BoxAction {
                    action: Box::new(HirExpr::Bool(true)),
                    vars: Box::new(x_var),
                    span,
                },
                fair_forall,
            ],
            span,
        );
        let spec = CompiledSpec {
            root_module: "QuantFair".to_owned(),
            module_names: vec!["QuantFair".to_owned()],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![OpDef {
                id: OpId(0),
                name: "Spec".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span,
                body: OpBody::Expr(spec_body),
                overridable: false,
            }],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let decomp = classify_spec_formula(&spec, OpId(0), &|id| id).expect("classify Spec");
        assert_eq!(decomp.quantified_fairness.len(), 1);
        assert_eq!(decomp.init, state_forall);
    }

    struct StubEval {
        spec: CompiledSpec,
        act_result: bool,
    }

    impl SpecEvaluator for StubEval {
        fn spec(&self) -> &CompiledSpec {
            &self.spec
        }
        fn eval_op(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
            _: &[Value],
        ) -> EvalResult<Value> {
            Ok(Value::Bool(true))
        }
        fn eval_hir(
            &self,
            _: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            let HirExpr::StateVar { var, .. } = expr else {
                return Ok(Value::Int(0));
            };
            let idx = usize::from(var.0);
            if in_prime {
                Ok(next_state.unwrap()[idx].clone().unwrap())
            } else {
                Ok(state[idx].clone())
            }
        }
        fn eval_assume(&self, _: &dyn EvalContext, _: usize) -> EvalResult<bool> {
            Ok(true)
        }
        fn generate_init(&self, _: &dyn EvalContext, _: OpId) -> EvalResult<Vec<State>> {
            Ok(Vec::new())
        }
        fn generate_next(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &State,
        ) -> EvalResult<Vec<Transition>> {
            Ok(Vec::new())
        }
        fn check_enabled(&self, _: &dyn EvalContext, _: &HirExpr, _: &State) -> EvalResult<bool> {
            Ok(false)
        }
        fn eval_action_bool(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &State,
            _: &State,
        ) -> EvalResult<bool> {
            Ok(self.act_result)
        }
    }

    struct StubCtx {
        intern: InternTable,
        cfg: CfgFile,
    }

    impl EvalContext for StubCtx {
        fn intern(&self) -> &InternTable {
            &self.intern
        }
        fn cfg(&self) -> &CfgFile {
            &self.cfg
        }
        fn resolve_op(&self, op: OpId) -> OpId {
            op
        }
        fn const_value(&self, _: ConstId) -> Option<&Value> {
            None
        }
        fn extern_value(&self, _: ExternId) -> Option<&Value> {
            None
        }
        fn cached_const_op(&self, _: OpId) -> Option<&Value> {
            None
        }
        fn symmetry_perms(&self) -> &[Perm] {
            &[]
        }
        fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
            crate::value::fingerprint128_values(&state.0)
        }
        fn random_element(&self, values: &[Value], _: Span) -> EvalResult<Value> {
            Ok(values[0].clone())
        }
    }

    fn stub_spec_for_checks(sp: Span) -> CompiledSpec {
        use crate::intern::{ModuleId, VarId};

        let x = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let make_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp,
            body: OpBody::Expr(body),
            overridable: false,
        };
        CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                make_op(0, "ConstFalse", OpLevel::Constant, HirExpr::Bool(false)),
                make_op(
                    1,
                    "BoxState",
                    OpLevel::Temporal,
                    HirExpr::Always(Box::new(x.clone()), sp),
                ),
                make_op(
                    2,
                    "BoxFalse",
                    OpLevel::Temporal,
                    HirExpr::Always(Box::new(HirExpr::Bool(false)), sp),
                ),
                make_op(3, "StateInv", OpLevel::State, x),
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        }
    }

    #[test]
    fn classify_cfg_checks_box_and_const() {
        let sp = Span::default();
        let spec = stub_spec_for_checks(sp);
        let cfg = CfgFile {
            invariants: vec!["ConstFalse".to_owned(), "StateInv".to_owned()],
            properties: vec![
                "ConstFalse".to_owned(),
                "BoxState".to_owned(),
                "BoxFalse".to_owned(),
            ],
            ..CfgFile::default()
        };
        let checks = classify_cfg_checks(&spec, &cfg, &|id| id).unwrap();
        assert_eq!(
            checks.const_invariants,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.invariants, vec![("StateInv".to_owned(), OpId(3))]);
        assert_eq!(
            checks.const_properties,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.box_invariants.len(), 2);
        assert_eq!(checks.box_invariants[0].0, "BoxState");
        assert_eq!(checks.box_invariants[1].0, "BoxFalse");
    }

    #[test]
    fn eval_box_action_check_stuttering() {
        use crate::intern::VarId;

        let sp = Span::default();
        let x = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let spec = stub_spec_for_checks(sp);
        let ctx = StubCtx {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        };
        let eval_false = StubEval {
            spec,
            act_result: false,
        };
        let prop_chk = ActionPropCheck {
            prop_name: "P".to_owned(),
            display_label: "P".to_owned(),
            span: Some(sp),
            action: HirExpr::Bool(false),
            vars: x,
            compiled_target: None,
        };
        let s0 = State(Box::new([Value::Int(1)]));
        let s0_stutter = State(Box::new([Value::Int(1)]));
        let s1 = State(Box::new([Value::Int(2)]));
        // Kills R2-M4: action=false + v' = v (stuttering) must succeed, v' /= v must fail.
        assert!(eval_box_action_check(&eval_false, &ctx, &prop_chk, &s0, &s0_stutter).unwrap());
        assert!(!eval_box_action_check(&eval_false, &ctx, &prop_chk, &s0, &s1).unwrap());
    }

    struct ConstValEval {
        spec: CompiledSpec,
        outcomes: std::collections::BTreeMap<OpId, EvalResult<Value>>,
    }

    impl SpecEvaluator for ConstValEval {
        fn spec(&self) -> &CompiledSpec {
            &self.spec
        }
        fn eval_op(
            &self,
            _: &dyn EvalContext,
            op: OpId,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
            _: &[Value],
        ) -> EvalResult<Value> {
            self.outcomes
                .get(&op)
                .cloned()
                .unwrap_or(Ok(Value::Bool(true)))
        }
        fn eval_hir(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
        ) -> EvalResult<Value> {
            Ok(Value::Bool(true))
        }
        fn eval_assume(&self, _: &dyn EvalContext, _: usize) -> EvalResult<bool> {
            Ok(true)
        }
        fn generate_init(&self, _: &dyn EvalContext, _: OpId) -> EvalResult<Vec<State>> {
            Ok(Vec::new())
        }
        fn generate_next(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &State,
        ) -> EvalResult<Vec<Transition>> {
            Ok(Vec::new())
        }
        fn check_enabled(&self, _: &dyn EvalContext, _: &HirExpr, _: &State) -> EvalResult<bool> {
            Ok(false)
        }
        fn eval_action_bool(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &State,
            _: &State,
        ) -> EvalResult<bool> {
            Ok(true)
        }
    }

    #[test]
    fn round14_eval_constant_checks_errors_and_m21() {
        let sp = Span::default();
        let spec = stub_spec_for_checks(sp);
        let ctx = StubCtx {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        };
        let mut outcomes = std::collections::BTreeMap::new();
        outcomes.insert(OpId(0), Ok(Value::Int(42)));
        outcomes.insert(
            OpId(1),
            Err(EvalError::new(
                EvalErrorKind::AssertFailed {
                    message: "boom".to_owned(),
                },
                sp,
            )),
        );
        outcomes.insert(OpId(2), Ok(Value::Bool(false)));
        let eval = ConstValEval { spec, outcomes };
        let checks = PropertyChecks {
            const_invariants: vec![("BadTypeInv".to_owned(), OpId(0))],
            const_properties: Vec::new(),
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks, 1),
            Some(CheckOutcome::Violated(
                Violation::EvalFailure { exit_code: 75, .. },
                _
            ))
        ));
        let checks_assert = PropertyChecks {
            const_invariants: Vec::new(),
            const_properties: vec![("AssertProp".to_owned(), OpId(1))],
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks_assert, 1),
            Some(CheckOutcome::Violated(
                Violation::AssertFailure {
                    exit_code: 75,
                    in_init: true,
                    ..
                },
                _
            ))
        ));
        let checks_false = PropertyChecks {
            const_invariants: Vec::new(),
            const_properties: vec![("FalseProp".to_owned(), OpId(2))],
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks_false, 1),
            Some(CheckOutcome::ConfigError(msg)) if msg.contains("The property of FalseProp is equal to FALSE")
        ));
    }
}
