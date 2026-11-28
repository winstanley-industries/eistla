//! Finite-state temporal & liveness checker using GPVW LTL-to-Büchi tableau
//! expansion and Tarjan SCC detection with Emerson–Lei fairness pruning for
//! `WF_v(A)` and `SF_v(A)`.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use eistla_ir::{
    BinOp, CompiledSpec, EvalContext, EvalError, EvalErrorKind, EvalResult, HirExpr, LocalId,
    LocalOpDef, OpBody, OpId, OpLevel, OpParam, Span, SpecEvaluator, State, TraceState, Value,
    Violation,
};

use crate::eval::HirEvaluator;

/// Finite state transition graph constructed by BFS or collected from a simulation trace.
#[derive(Clone, Debug)]
pub struct StateGraph {
    pub states: Vec<State>,
    pub init_indices: Vec<usize>,
    pub adj: Vec<Vec<usize>>,
    /// Raw concrete un-permuted destination states for each graph edge `(u, v)`
    /// when `SYMMETRY` is active, so action/fairness checks evaluate concrete
    /// transitions rather than canonicalized quotient targets.
    pub edge_targets: HashMap<(usize, usize), Vec<State>>,
}

impl StateGraph {
    fn edge_target_states(&self, u: usize, v: usize) -> &[State] {
        self.edge_targets
            .get(&(u, v))
            .filter(|raw| !raw.is_empty())
            .map_or(std::slice::from_ref(&self.states[v]), Vec::as_slice)
    }
}

/// Checks all `liveness` temporal formulas on a complete finite [`StateGraph`]
/// under the given `SPECIFICATION` `fairness` (`(is_strong, vars, action)`).
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any state, enabled, or action predicate fails.
pub fn check_liveness(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    properties: &[(String, OpId)],
) -> EvalResult<Option<Violation>> {
    check_liveness_with_quantified(eval, ctx, graph, fairness, &[], properties)
}

/// Checks all `liveness` temporal formulas on a complete finite [`StateGraph`]
/// under both unquantified and quantified `SPECIFICATION` fairness formulas.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any state, enabled, or action predicate fails.
pub fn check_liveness_with_quantified(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    properties: &[(String, OpId)],
) -> EvalResult<Option<Violation>> {
    let spec = eval.spec();
    let prop_exprs: Vec<(String, HirExpr)> = properties
        .iter()
        .map(|(name, op_id)| {
            let resolved = ctx.resolve_op(*op_id);
            (
                name.clone(),
                HirExpr::OpCall {
                    op: resolved,
                    args: Vec::new(),
                    span: spec.op(resolved).span,
                },
            )
        })
        .collect();
    check_liveness_exprs_with_quantified(
        eval,
        ctx,
        graph,
        fairness,
        quantified_fairness,
        &prop_exprs,
    )
}

/// Checks explicit temporal expressions on a complete finite [`StateGraph`]
/// under both unquantified and quantified `SPECIFICATION` fairness formulas.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any state, enabled, or action predicate fails.
pub fn check_liveness_exprs_with_quantified(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    properties: &[(String, HirExpr)],
) -> EvalResult<Option<Violation>> {
    check_graph_impl(
        eval,
        ctx,
        graph,
        fairness,
        quantified_fairness,
        properties,
        true,
        None,
    )
}

/// Checks all `liveness` temporal formulas on a finite simulation trace,
/// treating trace states that allow fair stuttering (or deadlocked trace ends)
/// as stuttering self-loops.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any predicate fails.
pub fn check_trace_liveness(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    fairness: &[(bool, HirExpr, HirExpr)],
    properties: &[(String, OpId)],
    trace: &[TraceState],
) -> EvalResult<Option<Violation>> {
    check_trace_liveness_with_quantified(eval, ctx, fairness, &[], properties, trace)
}

/// Checks all `liveness` temporal formulas on a finite simulation trace under
/// both unquantified and quantified `SPECIFICATION` fairness formulas.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any predicate fails.
pub fn check_trace_liveness_with_quantified(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    properties: &[(String, OpId)],
    trace: &[TraceState],
) -> EvalResult<Option<Violation>> {
    let spec = eval.spec();
    let prop_exprs: Vec<(String, HirExpr)> = properties
        .iter()
        .map(|(name, op_id)| {
            let resolved = ctx.resolve_op(*op_id);
            (
                name.clone(),
                HirExpr::OpCall {
                    op: resolved,
                    args: Vec::new(),
                    span: spec.op(resolved).span,
                },
            )
        })
        .collect();
    check_trace_liveness_exprs_with_quantified(
        eval,
        ctx,
        fairness,
        quantified_fairness,
        &prop_exprs,
        trace,
    )
}

/// Checks explicit temporal expressions on a finite simulation trace under
/// both unquantified and quantified `SPECIFICATION` fairness formulas.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any predicate fails.
pub fn check_trace_liveness_exprs_with_quantified(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    properties: &[(String, HirExpr)],
    trace: &[TraceState],
) -> EvalResult<Option<Violation>> {
    if trace.is_empty() || properties.is_empty() {
        return Ok(None);
    }

    let mut state_to_id: HashMap<&State, usize> = HashMap::new();
    let mut states = Vec::new();
    let mut adj: Vec<Vec<usize>> = Vec::new();

    for step in trace {
        if !state_to_id.contains_key(&step.state) {
            let id = states.len();
            state_to_id.insert(&step.state, id);
            states.push(step.state.clone());
            adj.push(Vec::new());
        }
    }

    let mut edge_labels: HashMap<(usize, usize), String> = HashMap::new();
    for win in trace.windows(2) {
        let u = state_to_id[&win[0].state];
        let v = state_to_id[&win[1].state];
        if !adj[u].contains(&v) {
            adj[u].push(v);
        }
        edge_labels
            .entry((u, v))
            .or_insert_with(|| win[1].action_label.clone());
    }

    let graph = StateGraph {
        states,
        init_indices: vec![0],
        adj,
        edge_targets: HashMap::new(),
    };
    check_graph_impl(
        eval,
        ctx,
        &graph,
        fairness,
        quantified_fairness,
        properties,
        true,
        Some(&edge_labels),
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_graph_impl(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    properties: &[(String, HirExpr)],
    allow_stutter: bool,
    edge_labels: Option<&HashMap<(usize, usize), String>>,
) -> EvalResult<Option<Violation>> {
    if properties.is_empty() || graph.states.is_empty() || graph.init_indices.is_empty() {
        return Ok(None);
    }

    let fair_info = precompute_fairness(eval, ctx, graph, fairness, quantified_fairness)?;

    for (prop_name, root) in properties {
        let mut builder = LtlBuilder::new(eval, ctx);
        let neg_ltl = builder.lower(root, true, &HashMap::new(), &[], 0)?;
        if !validate_ltl_actions(&neg_ltl, false) {
            return Err(EvalError::new(
                EvalErrorKind::UnsupportedTemporal {
                    message:
                        "Temporal formulas containing actions must be of forms <>[]A or []<>A."
                            .to_owned(),
                },
                root.span().unwrap_or_default(),
            ));
        }
        let tableau = build_tableau(neg_ltl);

        let state_atom_vals = evaluate_state_atoms(eval, ctx, graph, &builder.state_atoms)?;
        let edge_atom_vals = evaluate_edge_atoms(eval, ctx, graph, &builder.edge_atoms)?;

        if let Some((path_states, loop_start)) = find_fair_accepting_lasso(
            graph,
            &fair_info,
            &tableau,
            &state_atom_vals,
            &edge_atom_vals,
            allow_stutter,
        ) {
            let mut trace = Vec::with_capacity(path_states.len());
            for (step_idx, &uid) in path_states.iter().enumerate() {
                let action_label = if step_idx == 0 {
                    "Initial predicate".to_owned()
                } else if let Some(elbls) = edge_labels {
                    let prev = path_states[step_idx - 1];
                    elbls.get(&(prev, uid)).cloned().unwrap_or_else(|| {
                        if prev == uid {
                            "Stuttering".to_owned()
                        } else {
                            "Action".to_owned()
                        }
                    })
                } else {
                    "Action".to_owned()
                };
                trace.push(TraceState {
                    action_label,
                    state: graph.states[uid].clone(),
                });
            }
            return Ok(Some(Violation::Temporal {
                names: vec![prop_name.clone()],
                trace,
                loop_start,
            }));
        }
    }

    Ok(None)
}

struct FairnessData {
    is_strong: Vec<bool>,
    enabled: Vec<Vec<bool>>, // [state_id][fair_id]
    taken_edges: HashMap<(usize, usize, usize), Vec<bool>>, // (u, v, t_idx) -> [fair_id]
}

struct ConcreteFairness {
    is_strong: bool,
    vars: HirExpr,
    action: HirExpr,
    bound: Vec<(LocalId, Value)>,
}

#[allow(clippy::too_many_arguments)]
fn expand_fairness_quant_binders(
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    binders: &[eistla_ir::Binder],
    idx: usize,
    body: &HirExpr,
    env: &HashMap<LocalId, Value>,
    let_frames: &[Vec<LocalOpDef>],
    out: &mut Vec<ConcreteFairness>,
    depth: usize,
) -> EvalResult<()> {
    if idx == binders.len() {
        return expand_quantified_fairness(hir, ctx, body, env, let_frames, out, depth);
    }
    let bound_vec: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
    let set_expr = wrap_lets((*binders[idx].set).clone(), let_frames);
    let set_val = hir.eval_hir_with_locals(ctx, &set_expr, &[], None, false, &bound_vec)?;
    let elems = set_val.enumerate_at(binders[idx].span)?;
    for elem in elems {
        let mut child_env = env.clone();
        match &binders[idx].pattern {
            eistla_ir::BinderPattern::Single(id) => {
                child_env.insert(*id, elem);
            }
            eistla_ir::BinderPattern::Tuple(ids) => {
                let Value::Seq(items) = elem else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Tuple binder in quantified fairness requires tuple"
                                .to_owned(),
                        },
                        binders[idx].span,
                    ));
                };
                if items.len() != ids.len() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: format!(
                                "Tuple binder arity mismatch in quantified fairness: expected {}, got {}",
                                ids.len(),
                                items.len()
                            ),
                        },
                        binders[idx].span,
                    ));
                }
                for (id, item) in ids.iter().zip(items.iter()) {
                    child_env.insert(*id, item.clone());
                }
            }
        }
        expand_fairness_quant_binders(
            hir,
            ctx,
            binders,
            idx + 1,
            body,
            &child_env,
            let_frames,
            out,
            depth,
        )?;
    }
    Ok(())
}

fn expand_quantified_fairness(
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    env: &HashMap<LocalId, Value>,
    let_frames: &[Vec<LocalOpDef>],
    out: &mut Vec<ConcreteFairness>,
    depth: usize,
) -> EvalResult<()> {
    if depth > 64 {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Maximum fairness expansion depth exceeded".to_owned(),
            },
            expr.span().unwrap_or_default(),
        ));
    }
    match expr {
        HirExpr::WeakFairness { vars, action, .. } => {
            out.push(ConcreteFairness {
                is_strong: false,
                vars: wrap_lets(*vars.clone(), let_frames),
                action: wrap_lets(*action.clone(), let_frames),
                bound: env.iter().map(|(k, v)| (*k, v.clone())).collect(),
            });
            Ok(())
        }
        HirExpr::StrongFairness { vars, action, .. } => {
            out.push(ConcreteFairness {
                is_strong: true,
                vars: wrap_lets(*vars.clone(), let_frames),
                action: wrap_lets(*action.clone(), let_frames),
                bound: env.iter().map(|(k, v)| (*k, v.clone())).collect(),
            });
            Ok(())
        }
        HirExpr::And(items, _) => {
            for item in items {
                expand_quantified_fairness(hir, ctx, item, env, let_frames, out, depth + 1)?;
            }
            Ok(())
        }
        HirExpr::Forall { binders, body, .. } => expand_fairness_quant_binders(
            hir,
            ctx,
            binders,
            0,
            body,
            env,
            let_frames,
            out,
            depth + 1,
        ),
        HirExpr::OpCall { op, args, span } => {
            let resolved = ctx.resolve_op(*op);
            let op_def = hir.spec().op(resolved);
            let OpBody::Expr(inner) = &op_def.body else {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Unsupported fairness formula operator".to_owned(),
                    },
                    *span,
                ));
            };
            let mut child_env = env.clone();
            let bound_vec: Vec<(LocalId, Value)> =
                env.iter().map(|(k, v)| (*k, v.clone())).collect();
            for (param, arg) in op_def.params.iter().zip(args.iter()) {
                let arg_expr = wrap_lets(arg.clone(), let_frames);
                let val = hir.eval_hir_with_locals(ctx, &arg_expr, &[], None, false, &bound_vec)?;
                child_env.insert(param.local, val);
            }
            expand_quantified_fairness(hir, ctx, inner, &child_env, &[], out, depth + 1)
                .map_err(|e| e.with_frame(op_def.name.clone(), *span))
        }
        HirExpr::Let { defs, body, .. } => {
            let mut child_frames = let_frames.to_vec();
            child_frames.push(defs.clone());
            expand_quantified_fairness(hir, ctx, body, env, &child_frames, out, depth + 1)
        }
        HirExpr::LocalVar { local, span } => {
            expand_fairness_let_ref(hir, ctx, *local, &[], *span, env, let_frames, out, depth)
        }
        HirExpr::LocalCall { local, args, span } => {
            expand_fairness_let_ref(hir, ctx, *local, args, *span, env, let_frames, out, depth)
        }
        _ => Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Unsupported quantified fairness construct".to_owned(),
            },
            expr.span().unwrap_or_default(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_fairness_let_ref(
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    local: LocalId,
    args: &[HirExpr],
    span: Span,
    env: &HashMap<LocalId, Value>,
    let_frames: &[Vec<LocalOpDef>],
    out: &mut Vec<ConcreteFairness>,
    depth: usize,
) -> EvalResult<()> {
    for (idx, frame) in let_frames.iter().enumerate().rev() {
        let Some(def) = frame.iter().find(|d| d.local == local) else {
            continue;
        };
        if args.is_empty() && !def.params.is_empty() {
            continue;
        }
        let mut child_env = env.clone();
        if !def.params.is_empty() {
            let bound_vec: Vec<(LocalId, Value)> =
                env.iter().map(|(k, v)| (*k, v.clone())).collect();
            for (param, arg) in def.params.iter().zip(args.iter()) {
                let arg_expr = wrap_lets(arg.clone(), let_frames);
                let val = hir.eval_hir_with_locals(ctx, &arg_expr, &[], None, false, &bound_vec)?;
                child_env.insert(param.local, val);
            }
        }
        return expand_quantified_fairness(
            hir,
            ctx,
            &def.body,
            &child_env,
            &let_frames[..=idx],
            out,
            depth + 1,
        );
    }
    Err(EvalError::new(
        EvalErrorKind::EvalFailure {
            message: "Unsupported quantified fairness construct".to_owned(),
        },
        span,
    ))
}

fn precompute_fairness(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
) -> EvalResult<FairnessData> {
    let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
    let mut concrete: Vec<ConcreteFairness> = fairness
        .iter()
        .map(|(strong, vars, action)| ConcreteFairness {
            is_strong: *strong,
            vars: vars.clone(),
            action: action.clone(),
            bound: Vec::new(),
        })
        .collect();
    for qf in quantified_fairness {
        expand_quantified_fairness(&hir, ctx, qf, &HashMap::new(), &[], &mut concrete, 0)?;
    }

    let k = concrete.len();
    let is_strong: Vec<bool> = concrete.iter().map(|f| f.is_strong).collect();
    if k == 0 {
        return Ok(FairnessData {
            is_strong,
            enabled: vec![Vec::new(); graph.states.len()],
            taken_edges: HashMap::new(),
        });
    }

    let angle_actions: Vec<HirExpr> = concrete
        .iter()
        .map(|f| make_angle_action(&f.action, &f.vars))
        .collect();

    let mut enabled = vec![vec![false; k]; graph.states.len()];
    for (u, state) in graph.states.iter().enumerate() {
        for (f, (cf, angle)) in concrete.iter().zip(angle_actions.iter()).enumerate() {
            enabled[u][f] = if cf.bound.is_empty() {
                eval.check_enabled(ctx, angle, state)?
            } else {
                hir.check_enabled_with_locals(ctx, angle, state, &cf.bound)?
            };
        }
    }

    let mut taken_edges = HashMap::new();
    for (u, state_u) in graph.states.iter().enumerate() {
        for &v in &graph.adj[u] {
            let targets = graph.edge_target_states(u, v);
            for (t_idx, state_v) in targets.iter().enumerate() {
                let mut flags = vec![false; k];
                for (f, cf) in concrete.iter().enumerate() {
                    if eval_edge_action(eval, &hir, ctx, &cf.action, &cf.bound, state_u, state_v)?
                        && !eval_edge_vars_eq(
                            eval, &hir, ctx, &cf.vars, &cf.bound, state_u, state_v,
                        )?
                    {
                        flags[f] = true;
                    }
                }
                taken_edges.insert((u, v, t_idx), flags);
            }
        }
    }

    Ok(FairnessData {
        is_strong,
        enabled,
        taken_edges,
    })
}

fn make_angle_action(action: &HirExpr, vars: &HirExpr) -> HirExpr {
    let sp = action.span().unwrap_or_default();
    let v_changed = HirExpr::Not(
        Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(Box::new(vars.clone()), sp)),
            rhs: Box::new(vars.clone()),
            span: sp,
        }),
        sp,
    );
    HirExpr::And(vec![action.clone(), v_changed], sp)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ltl {
    True,
    False,
    StateAtom(usize, bool),
    EdgeAtom(usize, bool),
    And(Box<Ltl>, Box<Ltl>),
    Or(Box<Ltl>, Box<Ltl>),
    Until(usize, Box<Ltl>, Box<Ltl>),
    Release(Box<Ltl>, Box<Ltl>),
}

fn is_g(ltl: &Ltl) -> Option<&Ltl> {
    match ltl {
        Ltl::Release(lhs, rhs) if matches!(lhs.as_ref(), Ltl::False) => Some(rhs.as_ref()),
        _ => None,
    }
}

fn is_f(ltl: &Ltl) -> Option<&Ltl> {
    match ltl {
        Ltl::Until(_, lhs, rhs) if matches!(lhs.as_ref(), Ltl::True) => Some(rhs.as_ref()),
        _ => None,
    }
}

fn validate_ltl_actions(ltl: &Ltl, inside_temporal: bool) -> bool {
    if let Some(inner) = is_g(ltl) {
        return if matches!(is_f(inner), Some(Ltl::EdgeAtom(_, _))) {
            !inside_temporal
        } else {
            validate_ltl_actions(inner, true)
        };
    }
    if let Some(inner) = is_f(ltl) {
        return if matches!(is_g(inner), Some(Ltl::EdgeAtom(_, _))) {
            !inside_temporal
        } else {
            validate_ltl_actions(inner, true)
        };
    }
    match ltl {
        Ltl::True | Ltl::False | Ltl::StateAtom(_, _) => true,
        Ltl::EdgeAtom(_, _) => false,
        Ltl::And(a, b) | Ltl::Or(a, b) => {
            validate_ltl_actions(a, inside_temporal) && validate_ltl_actions(b, inside_temporal)
        }
        Ltl::Until(_, a, b) | Ltl::Release(a, b) => {
            validate_ltl_actions(a, true) && validate_ltl_actions(b, true)
        }
    }
}

#[derive(Clone)]
enum EdgePred {
    BoxAction {
        action: HirExpr,
        vars: HirExpr,
        bound: Vec<(LocalId, Value)>,
    },
    AngleAction {
        action: HirExpr,
        vars: HirExpr,
        bound: Vec<(LocalId, Value)>,
    },
}

const MAX_LTL_DEPTH: usize = 128;

fn wrap_lets(mut expr: HirExpr, let_frames: &[Vec<LocalOpDef>]) -> HirExpr {
    for defs in let_frames.iter().rev() {
        if !defs.is_empty() {
            let span = expr.span().unwrap_or_default();
            expr = HirExpr::Let {
                defs: defs.clone(),
                body: Box::new(expr),
                span,
            };
        }
    }
    expr
}

fn find_let_def(let_frames: &[Vec<LocalOpDef>], local: LocalId) -> Option<(usize, &LocalOpDef)> {
    for (idx, defs) in let_frames.iter().enumerate().rev() {
        if let Some(def) = defs.iter().find(|d| d.local == local) {
            return Some((idx, def));
        }
    }
    None
}

fn op_def_level_with_lets(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    op: OpId,
    visited_ops: &mut Vec<OpId>,
) -> OpLevel {
    let r = resolve_op(op);
    let op_def = spec.op(r);
    if op_def.level >= OpLevel::Temporal {
        return OpLevel::Temporal;
    }
    if let OpBody::Expr(b) = &op_def.body {
        if visited_ops.contains(&r) {
            OpLevel::Constant
        } else {
            visited_ops.push(r);
            let lvl = expr_level_with_lets(spec, resolve_op, b, &[], visited_ops, &mut Vec::new());
            visited_ops.pop();
            lvl
        }
    } else {
        op_def.level
    }
}

fn let_def_level_with_lets(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    local: LocalId,
    args: Option<&[HirExpr]>,
    let_frames: &[Vec<LocalOpDef>],
    visited_ops: &mut Vec<OpId>,
    visited_locals: &mut Vec<LocalId>,
) -> OpLevel {
    let mut lvl = args.map_or(OpLevel::Constant, |xs| {
        xs.iter()
            .map(|a| {
                expr_level_with_lets(spec, resolve_op, a, let_frames, visited_ops, visited_locals)
            })
            .max()
            .unwrap_or(OpLevel::Constant)
    });
    if let Some((idx, def)) = find_let_def(let_frames, local)
        && (args.is_some() || def.params.is_empty())
        && !visited_locals.contains(&local)
    {
        visited_locals.push(local);
        lvl = lvl.max(expr_level_with_lets(
            spec,
            resolve_op,
            &def.body,
            &let_frames[..=idx],
            visited_ops,
            visited_locals,
        ));
        visited_locals.pop();
    }
    lvl
}

fn expr_level_with_lets(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
    let_frames: &[Vec<LocalOpDef>],
    visited_ops: &mut Vec<OpId>,
    visited_locals: &mut Vec<LocalId>,
) -> OpLevel {
    match expr {
        HirExpr::Always(..)
        | HirExpr::Eventually(..)
        | HirExpr::LeadsTo(..)
        | HirExpr::BoxAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. } => OpLevel::Temporal,
        HirExpr::Enabled(..) | HirExpr::StateVar { .. } => OpLevel::State,
        HirExpr::Prime(..) | HirExpr::Unchanged(..) => OpLevel::Action,
        HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) | HirExpr::BuiltinSet(_) => {
            OpLevel::Constant
        }
        HirExpr::LocalVar { local, .. } => let_def_level_with_lets(
            spec,
            resolve_op,
            *local,
            None,
            let_frames,
            visited_ops,
            visited_locals,
        ),
        HirExpr::LocalCall { local, args, .. } => let_def_level_with_lets(
            spec,
            resolve_op,
            *local,
            Some(args),
            let_frames,
            visited_ops,
            visited_locals,
        ),
        HirExpr::Let { defs, body, .. } => {
            let mut child = let_frames.to_vec();
            child.push(defs.clone());
            expr_level_with_lets(spec, resolve_op, body, &child, visited_ops, visited_locals)
        }
        HirExpr::OpCall { op, args, .. } => {
            let arg_max = args
                .iter()
                .map(|a| {
                    expr_level_with_lets(
                        spec,
                        resolve_op,
                        a,
                        let_frames,
                        visited_ops,
                        visited_locals,
                    )
                })
                .max()
                .unwrap_or(OpLevel::Constant);
            arg_max.max(op_def_level_with_lets(spec, resolve_op, *op, visited_ops))
        }
        HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
            op_def_level_with_lets(spec, resolve_op, *op, visited_ops)
        }
        _ => {
            let mut lvl = OpLevel::Constant;
            expr.visit_children(&mut |c| {
                lvl = lvl.max(expr_level_with_lets(
                    spec,
                    resolve_op,
                    c,
                    let_frames,
                    visited_ops,
                    visited_locals,
                ));
            });
            lvl
        }
    }
}

fn callable_arg_to_local_def(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    param: &OpParam,
    arg: &HirExpr,
    caller_frames: &[Vec<LocalOpDef>],
    span: Span,
) -> LocalOpDef {
    match arg {
        HirExpr::LocalVar { local: src_lid, .. }
            if find_let_def(caller_frames, *src_lid).is_some_and(|(_, d)| !d.params.is_empty()) =>
        {
            let (src_idx, src_def) =
                find_let_def(caller_frames, *src_lid).expect("guarded by is_some_and");
            LocalOpDef {
                local: param.local,
                name: param.name.clone(),
                params: src_def.params.clone(),
                body: wrap_lets(src_def.body.clone(), &caller_frames[..=src_idx]),
                span,
            }
        }
        HirExpr::OpRef { op: f_op, .. } => {
            let f_def = spec.op(resolve_op(*f_op));
            LocalOpDef {
                local: param.local,
                name: param.name.clone(),
                params: f_def.params.clone(),
                body: HirExpr::OpCall {
                    op: *f_op,
                    args: f_def
                        .params
                        .iter()
                        .map(|p| HirExpr::LocalVar {
                            local: p.local,
                            span,
                        })
                        .collect(),
                    span,
                },
                span,
            }
        }
        HirExpr::Lambda { params, body, .. } => LocalOpDef {
            local: param.local,
            name: param.name.clone(),
            params: params
                .iter()
                .enumerate()
                .map(|(i, &lid)| OpParam {
                    name: format!("__ltl_p{i}"),
                    arity: 0,
                    local: lid,
                })
                .collect(),
            body: wrap_lets((**body).clone(), caller_frames),
            span,
        },
        _ => LocalOpDef {
            local: param.local,
            name: param.name.clone(),
            params: Vec::new(),
            body: wrap_lets(arg.clone(), caller_frames),
            span,
        },
    }
}

struct LtlBuilder<'a> {
    eval: &'a dyn SpecEvaluator,
    ctx: &'a dyn EvalContext,
    hir: HirEvaluator,
    state_atoms: Vec<(HirExpr, Vec<(LocalId, Value)>)>,
    edge_atoms: Vec<EdgePred>,
    next_until_id: usize,
}

impl<'a> LtlBuilder<'a> {
    fn new(eval: &'a dyn SpecEvaluator, ctx: &'a dyn EvalContext) -> Self {
        Self {
            eval,
            ctx,
            hir: HirEvaluator::new(Arc::new(eval.spec().clone())),
            state_atoms: Vec::new(),
            edge_atoms: Vec::new(),
            next_until_id: 0,
        }
    }

    fn eval_const_env(&self, expr: &HirExpr, env: &HashMap<LocalId, Value>) -> EvalResult<Value> {
        if env.is_empty() {
            self.eval.eval_hir(self.ctx, expr, &[], None, false)
        } else {
            let bound: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
            self.hir
                .eval_hir_with_locals(self.ctx, expr, &[], None, false, &bound)
        }
    }

    fn alloc_until(&mut self, a: Ltl, b: Ltl) -> Ltl {
        let id = self.next_until_id;
        self.next_until_id += 1;
        Ltl::Until(id, Box::new(a), Box::new(b))
    }

    fn push_state_atom(&mut self, expr: HirExpr, env: &HashMap<LocalId, Value>, pos: bool) -> Ltl {
        let bound: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
        let id = self.state_atoms.len();
        self.state_atoms.push((expr, bound));
        Ltl::StateAtom(id, pos)
    }

    fn push_edge_atom(&mut self, pred: EdgePred, pos: bool) -> Ltl {
        let id = self.edge_atoms.len();
        self.edge_atoms.push(pred);
        Ltl::EdgeAtom(id, pos)
    }

    fn make_always(sub: Ltl) -> Ltl {
        if matches!(&sub, Ltl::Release(lhs, _) if matches!(lhs.as_ref(), Ltl::False)) {
            sub
        } else {
            Ltl::Release(Box::new(Ltl::False), Box::new(sub))
        }
    }

    fn make_eventually(&mut self, sub: Ltl) -> Ltl {
        if matches!(&sub, Ltl::Until(_, lhs, _) if matches!(lhs.as_ref(), Ltl::True)) {
            sub
        } else {
            self.alloc_until(Ltl::True, sub)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_call_args_and_lower(
        &mut self,
        params: &[OpParam],
        args: &[HirExpr],
        callee_body: &HirExpr,
        caller_env: &HashMap<LocalId, Value>,
        caller_frames: &[Vec<LocalOpDef>],
        base_target_frames: &[Vec<LocalOpDef>],
        negate: bool,
        depth: usize,
        span: Span,
    ) -> EvalResult<Ltl> {
        if depth >= MAX_LTL_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Maximum operator recursion depth exceeded in temporal formula"
                        .to_owned(),
                },
                span,
            ));
        }
        if params.len() != args.len() {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: format!(
                        "Temporal operator expected {} argument(s), got {}",
                        params.len(),
                        args.len()
                    ),
                },
                span,
            ));
        }
        let spec = self.eval.spec();
        let resolve_op = |op| self.ctx.resolve_op(op);
        let mut child_env = caller_env.clone();
        let mut extra_defs = Vec::new();
        for (param, arg) in params.iter().zip(args.iter()) {
            if param.arity > 0 {
                extra_defs.push(callable_arg_to_local_def(
                    spec,
                    &resolve_op,
                    param,
                    arg,
                    caller_frames,
                    span,
                ));
                continue;
            }
            let wrapped = wrap_lets(arg.clone(), caller_frames);
            if expr_level_with_lets(
                spec,
                &resolve_op,
                arg,
                caller_frames,
                &mut Vec::new(),
                &mut Vec::new(),
            ) == OpLevel::Constant
            {
                let val = self.eval_const_env(&wrapped, caller_env)?;
                child_env.insert(param.local, val);
            } else {
                extra_defs.push(LocalOpDef {
                    local: param.local,
                    name: param.name.clone(),
                    params: Vec::new(),
                    body: wrapped,
                    span,
                });
            }
        }
        let mut target_frames = base_target_frames.to_vec();
        if !extra_defs.is_empty() {
            target_frames.push(extra_defs);
        }
        self.lower(callee_body, negate, &child_env, &target_frames, depth + 1)
    }

    #[allow(clippy::too_many_lines)]
    fn lower(
        &mut self,
        expr: &HirExpr,
        negate: bool,
        env: &HashMap<LocalId, Value>,
        let_frames: &[Vec<LocalOpDef>],
        depth: usize,
    ) -> EvalResult<Ltl> {
        let spec = self.eval.spec();
        let resolve_op = |op| self.ctx.resolve_op(op);
        let lvl = expr_level_with_lets(
            spec,
            &resolve_op,
            expr,
            let_frames,
            &mut Vec::new(),
            &mut Vec::new(),
        );

        if lvl <= OpLevel::State {
            return Ok(self.push_state_atom(wrap_lets(expr.clone(), let_frames), env, !negate));
        }
        if depth >= MAX_LTL_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Maximum operator recursion depth exceeded in temporal formula"
                        .to_owned(),
                },
                expr.span().unwrap_or_default(),
            ));
        }

        match expr {
            HirExpr::Not(inner, _) => self.lower(inner, !negate, env, let_frames, depth),
            HirExpr::And(items, _) => {
                if items.is_empty() {
                    return Ok(if negate { Ltl::False } else { Ltl::True });
                }
                let mut acc = self.lower(&items[0], negate, env, let_frames, depth)?;
                for item in &items[1..] {
                    let rhs = self.lower(item, negate, env, let_frames, depth)?;
                    acc = if negate {
                        Ltl::Or(Box::new(acc), Box::new(rhs))
                    } else {
                        Ltl::And(Box::new(acc), Box::new(rhs))
                    };
                }
                Ok(acc)
            }
            HirExpr::Or(items, _) => {
                if items.is_empty() {
                    return Ok(if negate { Ltl::True } else { Ltl::False });
                }
                let mut acc = self.lower(&items[0], negate, env, let_frames, depth)?;
                for item in &items[1..] {
                    let rhs = self.lower(item, negate, env, let_frames, depth)?;
                    acc = if negate {
                        Ltl::And(Box::new(acc), Box::new(rhs))
                    } else {
                        Ltl::Or(Box::new(acc), Box::new(rhs))
                    };
                }
                Ok(acc)
            }
            HirExpr::Implies(a, b, _) => {
                let lhs = self.lower(a, !negate, env, let_frames, depth)?;
                let rhs = self.lower(b, negate, env, let_frames, depth)?;
                if negate {
                    Ok(Ltl::And(Box::new(lhs), Box::new(rhs)))
                } else {
                    Ok(Ltl::Or(Box::new(lhs), Box::new(rhs)))
                }
            }
            HirExpr::Iff(a, b, _) => {
                let a_pos = self.lower(a, false, env, let_frames, depth)?;
                let a_neg = self.lower(a, true, env, let_frames, depth)?;
                let b_pos = self.lower(b, false, env, let_frames, depth)?;
                let b_neg = self.lower(b, true, env, let_frames, depth)?;
                let iff_pos = Ltl::Or(
                    Box::new(Ltl::And(Box::new(a_pos.clone()), Box::new(b_pos.clone()))),
                    Box::new(Ltl::And(Box::new(a_neg.clone()), Box::new(b_neg.clone()))),
                );
                if negate {
                    Ok(Ltl::Or(
                        Box::new(Ltl::And(Box::new(a_pos), Box::new(b_neg))),
                        Box::new(Ltl::And(Box::new(a_neg), Box::new(b_pos))),
                    ))
                } else {
                    Ok(iff_pos)
                }
            }
            HirExpr::Always(inner, _) => {
                let sub = self.lower(inner, negate, env, let_frames, depth)?;
                if negate {
                    Ok(self.make_eventually(sub))
                } else {
                    Ok(Self::make_always(sub))
                }
            }
            HirExpr::Eventually(inner, _) => {
                let sub = self.lower(inner, negate, env, let_frames, depth)?;
                if negate {
                    Ok(Self::make_always(sub))
                } else {
                    Ok(self.make_eventually(sub))
                }
            }
            HirExpr::LeadsTo(a, b, _) => {
                if negate {
                    // ~( [](a => <>b) ) = <>(a /\ []~b)
                    let a_pos = self.lower(a, false, env, let_frames, depth)?;
                    let b_neg = self.lower(b, true, env, let_frames, depth)?;
                    let always_not_b = Self::make_always(b_neg);
                    Ok(self
                        .alloc_until(Ltl::True, Ltl::And(Box::new(a_pos), Box::new(always_not_b))))
                } else {
                    // [](~a \/ <>b)
                    let a_neg = self.lower(a, true, env, let_frames, depth)?;
                    let b_pos = self.lower(b, false, env, let_frames, depth)?;
                    let ev_b = self.make_eventually(b_pos);
                    Ok(Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(Ltl::Or(Box::new(a_neg), Box::new(ev_b))),
                    ))
                }
            }
            HirExpr::BoxAction { action, vars, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let edge_atom = self.push_edge_atom(
                    EdgePred::BoxAction {
                        action: wrap_lets(*action.clone(), let_frames),
                        vars: wrap_lets(*vars.clone(), let_frames),
                        bound,
                    },
                    !negate,
                );
                if negate {
                    Ok(self.alloc_until(Ltl::True, edge_atom))
                } else {
                    Ok(Ltl::Release(Box::new(Ltl::False), Box::new(edge_atom)))
                }
            }
            HirExpr::WeakFairness { vars, action, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let wrapped_act = wrap_lets(*action.clone(), let_frames);
                let wrapped_vars = wrap_lets(*vars.clone(), let_frames);
                let angle = make_angle_action(&wrapped_act, &wrapped_vars);
                let enabled_expr =
                    HirExpr::Enabled(Box::new(angle), action.span().unwrap_or_default());
                let en_pos = self.push_state_atom(enabled_expr.clone(), env, true);
                let en_neg = self.push_state_atom(enabled_expr, env, false);
                let act_pos = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act.clone(),
                        vars: wrapped_vars.clone(),
                        bound: bound.clone(),
                    },
                    true,
                );
                let act_neg = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act,
                        vars: wrapped_vars,
                        bound,
                    },
                    false,
                );
                if negate {
                    // <>[] en /\ <>[] ~act
                    let fg_en = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(en_pos)),
                    );
                    let fg_not_act = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(act_neg)),
                    );
                    Ok(Ltl::And(Box::new(fg_en), Box::new(fg_not_act)))
                } else {
                    // []<> ~en \/ []<> act
                    let gf_not_en = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(self.alloc_until(Ltl::True, en_neg)),
                    );
                    let gf_act = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(self.alloc_until(Ltl::True, act_pos)),
                    );
                    Ok(Ltl::Or(Box::new(gf_not_en), Box::new(gf_act)))
                }
            }
            HirExpr::StrongFairness { vars, action, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let wrapped_act = wrap_lets(*action.clone(), let_frames);
                let wrapped_vars = wrap_lets(*vars.clone(), let_frames);
                let angle = make_angle_action(&wrapped_act, &wrapped_vars);
                let enabled_expr =
                    HirExpr::Enabled(Box::new(angle), action.span().unwrap_or_default());
                let en_pos = self.push_state_atom(enabled_expr.clone(), env, true);
                let en_neg = self.push_state_atom(enabled_expr, env, false);
                let act_pos = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act.clone(),
                        vars: wrapped_vars.clone(),
                        bound: bound.clone(),
                    },
                    true,
                );
                let act_neg = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act,
                        vars: wrapped_vars,
                        bound,
                    },
                    false,
                );
                if negate {
                    // []<> en /\ <>[] ~act
                    let gf_en = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(self.alloc_until(Ltl::True, en_pos)),
                    );
                    let fg_not_act = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(act_neg)),
                    );
                    Ok(Ltl::And(Box::new(gf_en), Box::new(fg_not_act)))
                } else {
                    // <>[] ~en \/ []<> act
                    let fg_not_en = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(en_neg)),
                    );
                    let gf_act = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(self.alloc_until(Ltl::True, act_pos)),
                    );
                    Ok(Ltl::Or(Box::new(fg_not_en), Box::new(gf_act)))
                }
            }
            HirExpr::OpCall { op, args, span } => {
                let resolved = self.ctx.resolve_op(*op);
                let op_def = spec.op(resolved);
                let OpBody::Expr(inner) = &op_def.body else {
                    return Ok(self.push_state_atom(
                        wrap_lets(expr.clone(), let_frames),
                        env,
                        !negate,
                    ));
                };
                self.bind_call_args_and_lower(
                    &op_def.params,
                    args,
                    inner,
                    env,
                    let_frames,
                    &[],
                    negate,
                    depth,
                    *span,
                )
                .map_err(|e| e.with_frame(op_def.name.clone(), *span))
            }
            HirExpr::LocalVar { local, .. } => {
                let Some((idx, def)) = find_let_def(let_frames, *local) else {
                    return Ok(self.push_state_atom(
                        wrap_lets(expr.clone(), let_frames),
                        env,
                        !negate,
                    ));
                };
                let body = def.body.clone();
                self.lower(&body, negate, env, &let_frames[..=idx], depth + 1)
            }
            HirExpr::LocalCall { local, args, span } => {
                let Some((idx, def)) = find_let_def(let_frames, *local) else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Local call target is not an operator".to_owned(),
                        },
                        *span,
                    ));
                };
                let params = def.params.clone();
                let body = def.body.clone();
                self.bind_call_args_and_lower(
                    &params,
                    args,
                    &body,
                    env,
                    let_frames,
                    &let_frames[..=idx],
                    negate,
                    depth,
                    *span,
                )
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => self.expand_temporal_quant(
                binders, 0, body, env, let_frames, depth, negate, true, *span,
            ),
            HirExpr::Exists {
                binders,
                body,
                span,
            } => self.expand_temporal_quant(
                binders, 0, body, env, let_frames, depth, negate, false, *span,
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let wrapped_cond = wrap_lets(*cond.clone(), let_frames);
                let c_pos = self.push_state_atom(wrapped_cond.clone(), env, true);
                let c_neg = self.push_state_atom(wrapped_cond, env, false);
                let t = self.lower(then_br, negate, env, let_frames, depth)?;
                let e = self.lower(else_br, negate, env, let_frames, depth)?;
                Ok(Ltl::Or(
                    Box::new(Ltl::And(Box::new(c_pos), Box::new(t))),
                    Box::new(Ltl::And(Box::new(c_neg), Box::new(e))),
                ))
            }
            HirExpr::Let { defs, body, .. } => {
                let mut child_frames = let_frames.to_vec();
                child_frames.push(defs.clone());
                self.lower(body, negate, env, &child_frames, depth)
            }
            _ => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Unsupported temporal formula construct".to_owned(),
                },
                expr.span().unwrap_or_default(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_temporal_quant(
        &mut self,
        binders: &[eistla_ir::Binder],
        idx: usize,
        body: &HirExpr,
        env: &HashMap<LocalId, Value>,
        let_frames: &[Vec<LocalOpDef>],
        depth: usize,
        negate: bool,
        is_forall: bool,
        span: Span,
    ) -> EvalResult<Ltl> {
        if idx == binders.len() {
            return self.lower(body, negate, env, let_frames, depth);
        }
        let set_val =
            self.eval_const_env(&wrap_lets(*binders[idx].set.clone(), let_frames), env)?;
        let elems = set_val.enumerate_at(binders[idx].span)?;
        let effective_and = is_forall ^ negate;
        if elems.is_empty() {
            return Ok(if effective_and { Ltl::True } else { Ltl::False });
        }
        let mut results = Vec::with_capacity(elems.len());
        for elem in elems {
            let mut child_env = env.clone();
            match &binders[idx].pattern {
                eistla_ir::BinderPattern::Single(id) => {
                    child_env.insert(*id, elem);
                }
                eistla_ir::BinderPattern::Tuple(ids) => {
                    let Value::Seq(items) = elem else {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Tuple binder in temporal quantifier requires tuple"
                                    .to_owned(),
                            },
                            span,
                        ));
                    };
                    if items.len() != ids.len() {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: format!(
                                    "Tuple binder arity mismatch in temporal quantifier: expected {}, got {}",
                                    ids.len(),
                                    items.len()
                                ),
                            },
                            span,
                        ));
                    }
                    for (id, item) in ids.iter().zip(items.iter()) {
                        child_env.insert(*id, item.clone());
                    }
                }
            }
            results.push(self.expand_temporal_quant(
                binders,
                idx + 1,
                body,
                &child_env,
                let_frames,
                depth,
                negate,
                is_forall,
                span,
            )?);
        }
        let mut acc = results.remove(0);
        for item in results {
            acc = if effective_and {
                Ltl::And(Box::new(acc), Box::new(item))
            } else {
                Ltl::Or(Box::new(acc), Box::new(item))
            };
        }
        Ok(acc)
    }
}

fn evaluate_state_atoms(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    atoms: &[(HirExpr, Vec<(LocalId, Value)>)],
) -> EvalResult<Vec<Vec<bool>>> {
    let mut results = vec![vec![false; atoms.len()]; graph.states.len()];
    let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
    for (u, state) in graph.states.iter().enumerate() {
        for (a_idx, (expr, bound)) in atoms.iter().enumerate() {
            let val = if bound.is_empty() {
                eval.eval_hir(ctx, expr, &state.0, None, false)?
            } else {
                hir.eval_hir_with_locals(ctx, expr, &state.0, None, false, bound)?
            };
            let Value::Bool(b) = val else {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "State predicate inside temporal property must return BOOLEAN"
                            .to_owned(),
                    },
                    expr.span().unwrap_or_default(),
                ));
            };
            results[u][a_idx] = b;
        }
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn eval_edge_action(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    action: &HirExpr,
    bound: &[(LocalId, Value)],
    state_u: &State,
    state_v: &State,
) -> EvalResult<bool> {
    if bound.is_empty() {
        eval.eval_action_bool(ctx, action, state_u, state_v)
    } else {
        hir.eval_action_bool_with_locals(ctx, action, state_u, state_v, bound)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_edge_vars_eq(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    vars: &HirExpr,
    bound: &[(LocalId, Value)],
    state_u: &State,
    state_v: &State,
) -> EvalResult<bool> {
    let next_partial: Vec<Option<Value>> = state_v.0.iter().cloned().map(Some).collect();
    let (v_cur, v_nxt) = if bound.is_empty() {
        (
            eval.eval_hir(ctx, vars, &state_u.0, Some(&next_partial), false)?,
            eval.eval_hir(ctx, vars, &state_u.0, Some(&next_partial), true)?,
        )
    } else {
        (
            hir.eval_hir_with_locals(ctx, vars, &state_u.0, Some(&next_partial), false, bound)?,
            hir.eval_hir_with_locals(ctx, vars, &state_u.0, Some(&next_partial), true, bound)?,
        )
    };
    v_cur.tla_eq(&v_nxt, vars.span().unwrap_or_default())
}

fn eval_single_edge_preds(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    state_u: &State,
    state_v: &State,
    preds: &[EdgePred],
) -> EvalResult<Vec<bool>> {
    let mut vals = vec![false; preds.len()];
    for (idx, pred) in preds.iter().enumerate() {
        vals[idx] = match pred {
            EdgePred::BoxAction {
                action,
                vars,
                bound,
            } => {
                eval_edge_action(eval, hir, ctx, action, bound, state_u, state_v)?
                    || eval_edge_vars_eq(eval, hir, ctx, vars, bound, state_u, state_v)?
            }
            EdgePred::AngleAction {
                action,
                vars,
                bound,
            } => {
                eval_edge_action(eval, hir, ctx, action, bound, state_u, state_v)?
                    && !eval_edge_vars_eq(eval, hir, ctx, vars, bound, state_u, state_v)?
            }
        };
    }
    Ok(vals)
}

type EdgeAtomMap = HashMap<(usize, usize, Option<usize>), Vec<bool>>;

fn evaluate_edge_atoms(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    preds: &[EdgePred],
) -> EvalResult<EdgeAtomMap> {
    let mut map = HashMap::new();
    if preds.is_empty() {
        return Ok(map);
    }
    let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
    for (u, state_u) in graph.states.iter().enumerate() {
        for &v in &graph.adj[u] {
            for (t_idx, state_v) in graph.edge_target_states(u, v).iter().enumerate() {
                if let std::collections::hash_map::Entry::Vacant(e) = map.entry((u, v, Some(t_idx)))
                {
                    e.insert(eval_single_edge_preds(
                        eval, &hir, ctx, state_u, state_v, preds,
                    )?);
                }
            }
        }
        map.insert(
            (u, u, None),
            eval_single_edge_preds(eval, &hir, ctx, state_u, state_u, preds)?,
        );
    }
    Ok(map)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TableauState {
    now_state: BTreeMap<usize, bool>,
    now_edge: BTreeMap<usize, bool>,
    next_obligations: BTreeSet<Ltl>,
    active_untils: BTreeSet<usize>,
    fulfilled_untils: BTreeSet<usize>,
}

struct Tableau {
    states: Vec<TableauState>,
    init_states: Vec<usize>,
    transitions: Vec<Vec<usize>>,
    until_ids: Vec<usize>,
}

fn collect_until_ids(ltl: &Ltl, out: &mut BTreeSet<usize>) {
    match ltl {
        Ltl::True | Ltl::False | Ltl::StateAtom(_, _) | Ltl::EdgeAtom(_, _) => {}
        Ltl::And(a, b) | Ltl::Or(a, b) | Ltl::Release(a, b) => {
            collect_until_ids(a, out);
            collect_until_ids(b, out);
        }
        Ltl::Until(id, a, b) => {
            out.insert(*id);
            collect_until_ids(a, out);
            collect_until_ids(b, out);
        }
    }
}

fn expand_obligations(obligations: &BTreeSet<Ltl>) -> Vec<TableauState> {
    let initial_pending: Vec<Ltl> = obligations.iter().cloned().collect();
    let mut acc = Vec::new();
    expand_rec(
        initial_pending,
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeSet::new(),
        BTreeSet::new(),
        BTreeSet::new(),
        &mut acc,
    );
    acc.sort();
    acc.dedup();
    acc
}

fn expand_rec(
    mut pending: Vec<Ltl>,
    mut now_state: BTreeMap<usize, bool>,
    mut now_edge: BTreeMap<usize, bool>,
    mut next_obligations: BTreeSet<Ltl>,
    mut active_untils: BTreeSet<usize>,
    fulfilled_untils: BTreeSet<usize>,
    out: &mut Vec<TableauState>,
) {
    while let Some(cur) = pending.pop() {
        match cur {
            Ltl::True => {}
            Ltl::False => return,
            Ltl::StateAtom(id, pos) => {
                if let Some(&prev) = now_state.get(&id)
                    && prev != pos
                {
                    return;
                }
                now_state.insert(id, pos);
            }
            Ltl::EdgeAtom(id, pos) => {
                if let Some(&prev) = now_edge.get(&id)
                    && prev != pos
                {
                    return;
                }
                now_edge.insert(id, pos);
            }
            Ltl::And(a, b) => {
                pending.push(*b);
                pending.push(*a);
            }
            Ltl::Or(a, b) => {
                let mut left = pending.clone();
                left.push(*a);
                expand_rec(
                    left,
                    now_state.clone(),
                    now_edge.clone(),
                    next_obligations.clone(),
                    active_untils.clone(),
                    fulfilled_untils.clone(),
                    out,
                );
                pending.push(*b);
            }
            Ltl::Until(id, a, b) => {
                let mut fulfill = pending.clone();
                fulfill.push(*b.clone());
                let mut fulf_active = active_untils.clone();
                fulf_active.insert(id);
                let mut fulf_set = fulfilled_untils.clone();
                fulf_set.insert(id);
                expand_rec(
                    fulfill,
                    now_state.clone(),
                    now_edge.clone(),
                    next_obligations.clone(),
                    fulf_active,
                    fulf_set,
                    out,
                );

                active_untils.insert(id);
                next_obligations.insert(Ltl::Until(id, a.clone(), b));
                pending.push(*a);
            }
            Ltl::Release(a, b) => {
                pending.push(*b.clone());
                let mut left = pending.clone();
                left.push(*a.clone());
                expand_rec(
                    left,
                    now_state.clone(),
                    now_edge.clone(),
                    next_obligations.clone(),
                    active_untils.clone(),
                    fulfilled_untils.clone(),
                    out,
                );
                next_obligations.insert(Ltl::Release(a, b));
            }
        }
    }
    out.push(TableauState {
        now_state,
        now_edge,
        next_obligations,
        active_untils,
        fulfilled_untils,
    });
}

fn build_tableau(root: Ltl) -> Tableau {
    let mut all_untils = BTreeSet::new();
    collect_until_ids(&root, &mut all_untils);
    let until_ids: Vec<usize> = all_untils.into_iter().collect();

    let mut init_ob = BTreeSet::new();
    init_ob.insert(root);

    let mut states = Vec::new();
    let mut state_map: BTreeMap<TableauState, usize> = BTreeMap::new();
    let mut by_obligations: BTreeMap<BTreeSet<Ltl>, Vec<usize>> = BTreeMap::new();

    let mut get_or_expand = |obs: &BTreeSet<Ltl>,
                             states: &mut Vec<TableauState>,
                             state_map: &mut BTreeMap<TableauState, usize>|
     -> Vec<usize> {
        if let Some(existing) = by_obligations.get(obs) {
            return existing.clone();
        }
        let expanded = expand_obligations(obs);
        let mut ids = Vec::with_capacity(expanded.len());
        for ts in expanded {
            let id = if let Some(&existing) = state_map.get(&ts) {
                existing
            } else {
                let id = states.len();
                state_map.insert(ts.clone(), id);
                states.push(ts);
                id
            };
            ids.push(id);
        }
        by_obligations.insert(obs.clone(), ids.clone());
        ids
    };

    let init_states = get_or_expand(&init_ob, &mut states, &mut state_map);
    let mut transitions = Vec::new();
    let mut idx = 0;
    while idx < states.len() {
        let next_obs = states[idx].next_obligations.clone();
        let next_ids = get_or_expand(&next_obs, &mut states, &mut state_map);
        transitions.push(next_ids);
        idx += 1;
    }

    Tableau {
        states,
        init_states,
        transitions,
        until_ids,
    }
}

fn state_matches_tableau(state_vals: &[bool], ts: &TableauState) -> bool {
    ts.now_state
        .iter()
        .all(|(&atom_id, &expected)| state_vals[atom_id] == expected)
}

fn edge_matches_tableau(edge_vals: Option<&Vec<bool>>, ts: &TableauState) -> bool {
    if ts.now_edge.is_empty() {
        return true;
    }
    let Some(vals) = edge_vals else {
        return false;
    };
    ts.now_edge
        .iter()
        .all(|(&atom_id, &expected)| vals[atom_id] == expected)
}

#[allow(clippy::too_many_lines)]
fn find_fair_accepting_lasso(
    graph: &StateGraph,
    fair: &FairnessData,
    tableau: &Tableau,
    state_atom_vals: &[Vec<bool>],
    edge_atom_vals: &EdgeAtomMap,
    allow_stutter: bool,
) -> Option<(Vec<usize>, Option<usize>)> {
    let n_tab = tableau.states.len();
    if n_tab == 0 {
        return None;
    }

    let mut prod_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut prod_nodes: Vec<(usize, usize)> = Vec::new();
    let mut parent: Vec<Option<usize>> = Vec::new();
    let mut init_prod = Vec::new();
    let mut queue = VecDeque::new();

    for &u0 in &graph.init_indices {
        for &q0 in &tableau.init_states {
            if state_matches_tableau(&state_atom_vals[u0], &tableau.states[q0])
                && let std::collections::hash_map::Entry::Vacant(e) = prod_map.entry((u0, q0))
            {
                let pid = prod_nodes.len();
                e.insert(pid);
                prod_nodes.push((u0, q0));
                parent.push(None);
                init_prod.push(pid);
                queue.push_back(pid);
            }
        }
    }

    let mut prod_adj: Vec<Vec<(usize, Option<usize>)>> = Vec::new();
    while let Some(pid) = queue.pop_front() {
        let (u, q) = prod_nodes[pid];
        let mut edges = Vec::new();

        for &w in &graph.adj[u] {
            for t_idx in 0..graph.edge_target_states(u, w).len() {
                let e_vals = edge_atom_vals.get(&(u, w, Some(t_idx)));
                if !edge_matches_tableau(e_vals, &tableau.states[q]) {
                    continue;
                }
                for &q_next in &tableau.transitions[q] {
                    if state_matches_tableau(&state_atom_vals[w], &tableau.states[q_next]) {
                        let next_pid = if let Some(&id) = prod_map.get(&(w, q_next)) {
                            id
                        } else {
                            let id = prod_nodes.len();
                            prod_map.insert((w, q_next), id);
                            prod_nodes.push((w, q_next));
                            parent.push(Some(pid));
                            queue.push_back(id);
                            id
                        };
                        edges.push((next_pid, Some(t_idx)));
                    }
                }
            }
        }

        if allow_stutter {
            let e_vals = edge_atom_vals.get(&(u, u, None));
            if edge_matches_tableau(e_vals, &tableau.states[q]) {
                for &q_next in &tableau.transitions[q] {
                    if state_matches_tableau(&state_atom_vals[u], &tableau.states[q_next]) {
                        let next_pid = if let Some(&id) = prod_map.get(&(u, q_next)) {
                            id
                        } else {
                            let id = prod_nodes.len();
                            prod_map.insert((u, q_next), id);
                            prod_nodes.push((u, q_next));
                            parent.push(Some(pid));
                            queue.push_back(id);
                            id
                        };
                        edges.push((next_pid, None));
                    }
                }
            }
        }

        while prod_adj.len() <= pid {
            prod_adj.push(Vec::new());
        }
        prod_adj[pid] = edges;
    }

    let all_nodes: Vec<bool> = vec![true; prod_nodes.len()];
    let accepting_scc =
        find_accepting_scc_in_subset(&prod_nodes, &prod_adj, &all_nodes, fair, tableau)?;

    // Build concrete counterexample trace: shortest prefix to `entry` in `accepting_scc`,
    // then concrete cycle inside `accepting_scc`.
    let entry = accepting_scc[0];
    let mut prefix_pids = Vec::new();
    let mut cur = Some(entry);
    while let Some(p) = cur {
        prefix_pids.push(p);
        cur = parent[p];
    }
    prefix_pids.reverse();

    let scc_set: BTreeSet<usize> = accepting_scc.iter().copied().collect();
    let mut cycle_pids = build_scc_cycle(entry, &scc_set, &prod_nodes, &prod_adj, fair, tableau);
    if cycle_pids.is_empty() {
        let trace_states: Vec<usize> = prefix_pids.iter().map(|&p| prod_nodes[p].0).collect();
        let loop_idx = trace_states.len().saturating_sub(1);
        return Some((trace_states, Some(loop_idx)));
    }

    let loop_start = prefix_pids.len() - 1;
    // `cycle_pids` starts at `entry` and ends at `entry`; skip duplicate initial `entry`.
    let _ = cycle_pids.remove(0);
    // Drop trailing `entry` if it repeats `prefix_pids[loop_start]` identically on a pure stutter,
    // keeping explicit state cycle when non-trivial.
    let mut full_pids = prefix_pids;
    full_pids.extend(cycle_pids);
    let mut trace_states: Vec<usize> = full_pids.iter().map(|&p| prod_nodes[p].0).collect();
    if trace_states.len() > loop_start + 1 && trace_states.last() == Some(&trace_states[loop_start])
    {
        trace_states.pop();
    }
    Some((trace_states, Some(loop_start)))
}

fn find_accepting_scc_in_subset(
    prod_nodes: &[(usize, usize)],
    prod_adj: &[Vec<(usize, Option<usize>)>],
    allowed: &[bool],
    fair: &FairnessData,
    tableau: &Tableau,
) -> Option<Vec<usize>> {
    let sccs = tarjan_sccs(prod_adj, allowed);
    for scc in sccs {
        let is_non_trivial = if scc.len() > 1 {
            true
        } else {
            let v = scc[0];
            prod_adj[v].iter().any(|&(dst, _)| dst == v)
        };
        if !is_non_trivial {
            continue;
        }

        // 1. Check all Büchi `Until` obligations.
        let buchi_ok = tableau.until_ids.iter().all(|&uid| {
            scc.iter().any(|&pid| {
                let ts = &tableau.states[prod_nodes[pid].1];
                !ts.active_untils.contains(&uid) || ts.fulfilled_untils.contains(&uid)
            })
        });
        if !buchi_ok {
            continue;
        }

        // 2. Check all fairness constraints (`WF` and `SF`).
        let scc_set: BTreeSet<usize> = scc.iter().copied().collect();
        let mut prune_nodes: Option<usize> = None;
        let mut fair_ok = true;

        for (f_idx, &strong) in fair.is_strong.iter().enumerate() {
            let any_edge_taken = scc.iter().any(|&src| {
                prod_adj[src].iter().any(|&(dst, edge_idx)| {
                    let Some(t_idx) = edge_idx else {
                        return false;
                    };
                    if !scc_set.contains(&dst) {
                        return false;
                    }
                    let u = prod_nodes[src].0;
                    let w = prod_nodes[dst].0;
                    fair.taken_edges
                        .get(&(u, w, t_idx))
                        .is_some_and(|flags| flags[f_idx])
                })
            });
            if any_edge_taken {
                continue;
            }
            if strong {
                let any_enabled = scc
                    .iter()
                    .any(|&pid| fair.enabled[prod_nodes[pid].0][f_idx]);
                if any_enabled {
                    prune_nodes = Some(f_idx);
                    fair_ok = false;
                    break;
                }
            } else {
                let all_enabled = scc
                    .iter()
                    .all(|&pid| fair.enabled[prod_nodes[pid].0][f_idx]);
                if all_enabled {
                    fair_ok = false;
                    break;
                }
            }
        }

        if fair_ok {
            return Some(scc);
        }

        if let Some(f_idx) = prune_nodes {
            let mut sub_allowed = vec![false; prod_nodes.len()];
            for &pid in &scc {
                if !fair.enabled[prod_nodes[pid].0][f_idx] {
                    sub_allowed[pid] = true;
                }
            }
            if let Some(found) =
                find_accepting_scc_in_subset(prod_nodes, prod_adj, &sub_allowed, fair, tableau)
            {
                return Some(found);
            }
        }
    }
    None
}

fn tarjan_sccs(adj: &[Vec<(usize, Option<usize>)>], allowed: &[bool]) -> Vec<Vec<usize>> {
    struct Tarjan<'a> {
        adj: &'a [Vec<(usize, Option<usize>)>],
        allowed: &'a [bool],
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    fn strongconnect(v: usize, t: &mut Tarjan<'_>) {
        t.indices[v] = Some(t.index);
        t.lowlink[v] = t.index;
        t.index += 1;
        t.stack.push(v);
        t.on_stack[v] = true;

        for &(w, _) in &t.adj[v] {
            if !t.allowed[w] {
                continue;
            }
            if t.indices[w].is_none() {
                strongconnect(w, t);
                t.lowlink[v] = t.lowlink[v].min(t.lowlink[w]);
            } else if t.on_stack[w] {
                t.lowlink[v] = t.lowlink[v].min(t.indices[w].expect("indexed"));
            }
        }

        if Some(t.lowlink[v]) == t.indices[v] {
            let mut scc = Vec::new();
            while let Some(w) = t.stack.pop() {
                t.on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            t.sccs.push(scc);
        }
    }

    let n = adj.len();
    let mut t = Tarjan {
        adj,
        allowed,
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for (v, &is_allowed) in allowed.iter().enumerate().take(n) {
        if is_allowed && t.indices[v].is_none() {
            strongconnect(v, &mut t);
        }
    }
    t.sccs
}

fn build_scc_cycle(
    entry: usize,
    scc_set: &BTreeSet<usize>,
    prod_nodes: &[(usize, usize)],
    prod_adj: &[Vec<(usize, Option<usize>)>],
    fair: &FairnessData,
    tableau: &Tableau,
) -> Vec<usize> {
    let mut cycle = vec![entry];
    let mut cur = entry;

    // Ensure at least one step if self-loop exists, and visit every required Büchi node.
    for &uid in &tableau.until_ids {
        let already = cycle.iter().any(|&p| {
            let ts = &tableau.states[prod_nodes[p].1];
            !ts.active_untils.contains(&uid) || ts.fulfilled_untils.contains(&uid)
        });
        if already {
            continue;
        }
        if let Some(seg) = bfs_in_scc(cur, scc_set, prod_adj, |p| {
            let ts = &tableau.states[prod_nodes[p].1];
            !ts.active_untils.contains(&uid) || ts.fulfilled_untils.contains(&uid)
        }) {
            cycle.extend_from_slice(&seg[1..]);
            cur = *cycle.last().expect("non-empty");
        }
    }

    // Visit at least one satisfying transition/state for each fairness constraint in the SCC.
    for f_idx in 0..fair.is_strong.len() {
        let has_disabled =
            !fair.is_strong[f_idx] && cycle.iter().any(|&p| !fair.enabled[prod_nodes[p].0][f_idx]);
        if has_disabled {
            continue;
        }
        let has_edge_taken = cycle.windows(2).any(|w| {
            let u = prod_nodes[w[0]].0;
            let v = prod_nodes[w[1]].0;
            prod_adj[w[0]].iter().any(|&(dst, edge_idx)| {
                dst == w[1]
                    && edge_idx.is_some_and(|t_idx| {
                        fair.taken_edges
                            .get(&(u, v, t_idx))
                            .is_some_and(|flags| flags[f_idx])
                    })
            })
        });
        if has_edge_taken {
            continue;
        }
        if !fair.is_strong[f_idx]
            && let Some(seg) = bfs_in_scc(cur, scc_set, prod_adj, |p| {
                !fair.enabled[prod_nodes[p].0][f_idx]
            })
        {
            cycle.extend_from_slice(&seg[1..]);
            cur = *cycle.last().expect("non-empty");
            continue;
        }
        if let Some((src, dst)) = find_fair_edge_in_scc(scc_set, prod_nodes, prod_adj, fair, f_idx)
            && let Some(seg) = bfs_in_scc(cur, scc_set, prod_adj, |p| p == src)
        {
            cycle.extend_from_slice(&seg[1..]);
            cycle.push(dst);
            cur = dst;
        }
    }

    if cycle.len() == 1 {
        if prod_adj[cur].iter().any(|&(dst, _)| dst == entry) {
            cycle.push(entry);
            return cycle;
        }
        if let Some(&(dst, _)) = prod_adj[cur].iter().find(|&&(d, _)| scc_set.contains(&d)) {
            cycle.push(dst);
            cur = dst;
        }
    }

    if cur != entry
        && let Some(back) = bfs_in_scc(cur, scc_set, prod_adj, |p| p == entry)
    {
        cycle.extend_from_slice(&back[1..]);
    }
    cycle
}

fn find_fair_edge_in_scc(
    scc_set: &BTreeSet<usize>,
    prod_nodes: &[(usize, usize)],
    prod_adj: &[Vec<(usize, Option<usize>)>],
    fair: &FairnessData,
    f_idx: usize,
) -> Option<(usize, usize)> {
    for &src in scc_set {
        for &(dst, edge_idx) in &prod_adj[src] {
            let Some(t_idx) = edge_idx else {
                continue;
            };
            if scc_set.contains(&dst) {
                let u = prod_nodes[src].0;
                let w = prod_nodes[dst].0;
                if fair
                    .taken_edges
                    .get(&(u, w, t_idx))
                    .is_some_and(|flags| flags[f_idx])
                {
                    return Some((src, dst));
                }
            }
        }
    }
    None
}

fn bfs_in_scc<F>(
    start: usize,
    scc_set: &BTreeSet<usize>,
    prod_adj: &[Vec<(usize, Option<usize>)>],
    target: F,
) -> Option<Vec<usize>>
where
    F: Fn(usize) -> bool,
{
    if target(start) {
        return Some(vec![start]);
    }
    let mut queue = VecDeque::new();
    let mut prev: HashMap<usize, usize> = HashMap::new();
    queue.push_back(start);
    prev.insert(start, start);

    while let Some(u) = queue.pop_front() {
        for &(v, _) in &prod_adj[u] {
            if !scc_set.contains(&v) || prev.contains_key(&v) {
                continue;
            }
            prev.insert(v, u);
            if target(v) {
                let mut path = vec![v];
                let mut c = u;
                while c != start {
                    path.push(c);
                    c = prev[&c];
                }
                path.push(start);
                path.reverse();
                return Some(path);
            }
            queue.push_back(v);
        }
    }
    None
}
