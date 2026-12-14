//! Finite-state temporal & liveness checker using GPVW LTL-to-Büchi tableau
//! expansion and Tarjan SCC detection with Emerson–Lei fairness pruning for
//! `WF_v(A)` and `SF_v(A)`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use eistla_ir::{
    BinOp, BuiltinOp, CompiledSpec, EvalContext, EvalError, EvalErrorKind, EvalResult, HirExpr,
    LocalId, LocalOpDef, OpBody, OpId, OpLevel, OpParam, SolverLetSeqsGuard, Span, SpecEvaluator,
    State, TraceState, Value, Violation, unwrap_inst_wrapper_target,
};

use crate::eval::HirEvaluator;

/// Finite state transition graph constructed by BFS or collected from a simulation trace.
#[derive(Clone, Debug)]
pub struct StateGraph {
    pub states: Vec<State>,
    pub init_indices: Vec<usize>,
    /// Concrete un-canonicalized initial states satisfying `Init` and state
    /// constraints when `SYMMETRY` is active, so [`expand_symmetry_graph`]
    /// only marks actual `Init`-satisfying orbit elements as initial states.
    pub concrete_init_states: Vec<State>,
    pub adj: Vec<Vec<usize>>,
    /// Raw concrete un-permuted destination states for each graph edge `(u, v)`
    /// when `SYMMETRY` is active, so action/fairness checks evaluate concrete
    /// transitions rather than canonicalized quotient targets.
    pub edge_targets: HashMap<(usize, usize), Vec<State>>,
    /// Action label for each transition `(u, v, t_idx)` where `t_idx` is
    /// `Some(idx)` matching the index in `edge_target_states(u, v)`, or `None`
    /// for stuttering transitions.
    pub edge_labels: HashMap<(usize, usize, Option<usize>), String>,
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
    check_liveness_exprs_with_assumptions(
        eval,
        ctx,
        graph,
        fairness,
        quantified_fairness,
        &[],
        properties,
    )
}

/// Checks explicit temporal expressions on a complete finite [`StateGraph`]
/// under both unquantified/quantified `SPECIFICATION` fairness formulas and
/// additional temporal assumptions from `SPECIFICATION`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any state, enabled, or action predicate fails.
pub fn check_liveness_exprs_with_assumptions(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    temporal_assumptions: &[HirExpr],
    properties: &[(String, HirExpr)],
) -> EvalResult<Option<Violation>> {
    check_graph_impl(
        eval,
        ctx,
        graph,
        fairness,
        quantified_fairness,
        temporal_assumptions,
        properties,
        true,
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
    check_trace_liveness_exprs_with_assumptions(
        eval,
        ctx,
        fairness,
        quantified_fairness,
        &[],
        properties,
        trace,
    )
}

/// Checks explicit temporal expressions on a finite simulation trace under
/// unquantified/quantified `SPECIFICATION` fairness formulas and additional
/// temporal assumptions from `SPECIFICATION`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating any predicate fails.
pub fn check_trace_liveness_exprs_with_assumptions(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    temporal_assumptions: &[HirExpr],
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

    let mut edge_labels: HashMap<(usize, usize, Option<usize>), String> = HashMap::new();
    for win in trace.windows(2) {
        let u = state_to_id[&win[0].state];
        let v = state_to_id[&win[1].state];
        if !adj[u].contains(&v) {
            adj[u].push(v);
        }
        edge_labels
            .entry((u, v, Some(0)))
            .or_insert_with(|| win[1].action_label.clone());
    }

    let graph = StateGraph {
        states,
        init_indices: vec![0],
        concrete_init_states: Vec::new(),
        adj,
        edge_targets: HashMap::new(),
        edge_labels,
    };
    check_graph_impl(
        eval,
        ctx,
        &graph,
        fairness,
        quantified_fairness,
        temporal_assumptions,
        properties,
        true,
    )
}

fn permute_state(state: &State, perm: &eistla_ir::Perm) -> State {
    if perm.is_identity() {
        return state.clone();
    }
    let vals: Vec<Value> = state.0.iter().map(|v| v.permute(perm)).collect();
    State(vals.into_boxed_slice())
}

fn expand_symmetry_graph(graph: &StateGraph, perms: &[eistla_ir::Perm]) -> StateGraph {
    let n_quotient = graph.states.len();
    let mut concrete_states: Vec<State> = Vec::with_capacity(n_quotient);
    let mut state_to_cid: HashMap<(usize, State), usize> = HashMap::new();
    let mut orbit_cids: Vec<Vec<usize>> = vec![Vec::new(); n_quotient];
    let mut perm_to_cid: Vec<Vec<usize>> = vec![Vec::with_capacity(perms.len()); n_quotient];

    for (u, st) in graph.states.iter().enumerate() {
        for perm in perms {
            let c_state = permute_state(st, perm);
            let cid = if let Some(&existing) = state_to_cid.get(&(u, c_state.clone())) {
                existing
            } else {
                let id = concrete_states.len();
                state_to_cid.insert((u, c_state.clone()), id);
                concrete_states.push(c_state);
                orbit_cids[u].push(id);
                id
            };
            perm_to_cid[u].push(cid);
        }
    }

    let init_filter: Option<HashSet<&State>> = (!graph.concrete_init_states.is_empty())
        .then(|| graph.concrete_init_states.iter().collect());
    let mut init_indices = Vec::new();
    let mut seen_init = HashSet::new();
    for &u0 in &graph.init_indices {
        if let Some(cids) = orbit_cids.get(u0) {
            for &cid in cids {
                if init_filter
                    .as_ref()
                    .is_none_or(|allowed| allowed.contains(&concrete_states[cid]))
                    && seen_init.insert(cid)
                {
                    init_indices.push(cid);
                }
            }
        }
    }

    let n_conc = concrete_states.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_conc];
    let mut edge_targets: HashMap<(usize, usize), Vec<State>> = HashMap::new();
    let mut edge_labels: HashMap<(usize, usize, Option<usize>), String> = HashMap::new();

    for u in 0..n_quotient {
        for &v in &graph.adj[u] {
            let targets = graph.edge_target_states(u, v);
            for (t_idx, dst_raw) in targets.iter().enumerate() {
                let lbl = graph
                    .edge_labels
                    .get(&(u, v, Some(t_idx)))
                    .or_else(|| graph.edge_labels.get(&(u, v, Some(0))))
                    .cloned()
                    .unwrap_or_else(|| "Action".to_owned());
                for (g_idx, perm) in perms.iter().enumerate() {
                    let src_cid = perm_to_cid[u][g_idx];
                    let permuted_dst = permute_state(dst_raw, perm);
                    let dst_cid = state_to_cid
                        .get(&(v, permuted_dst.clone()))
                        .copied()
                        .or_else(|| {
                            orbit_cids[v]
                                .iter()
                                .copied()
                                .find(|&cid| concrete_states[cid] == permuted_dst)
                        })
                        .unwrap_or(perm_to_cid[v][g_idx]);
                    adj[src_cid].push(dst_cid);
                    let entry = edge_targets.entry((src_cid, dst_cid)).or_default();
                    if let Some(pos) = entry.iter().position(|s| s == &permuted_dst) {
                        edge_labels
                            .entry((src_cid, dst_cid, Some(pos)))
                            .or_insert_with(|| lbl.clone());
                    } else {
                        let new_idx = entry.len();
                        entry.push(permuted_dst);
                        edge_labels.insert((src_cid, dst_cid, Some(new_idx)), lbl.clone());
                    }
                }
            }
        }
    }

    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    StateGraph {
        states: concrete_states,
        init_indices,
        concrete_init_states: graph.concrete_init_states.clone(),
        adj,
        edge_targets,
        edge_labels,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn check_graph_impl(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    fairness: &[(bool, HirExpr, HirExpr)],
    quantified_fairness: &[HirExpr],
    temporal_assumptions: &[HirExpr],
    properties: &[(String, HirExpr)],
    allow_stutter: bool,
) -> EvalResult<Option<Violation>> {
    if properties.is_empty() {
        return Ok(None);
    }

    let perms = ctx.symmetry_perms();
    let expanded_graph: Cow<'_, StateGraph> =
        if perms.len() > 1 && !graph.states.is_empty() && !graph.init_indices.is_empty() {
            Cow::Owned(expand_symmetry_graph(graph, perms))
        } else {
            Cow::Borrowed(graph)
        };
    let graph = expanded_graph.as_ref();

    let mut lowered_props = Vec::with_capacity(properties.len());
    for (prop_name, root) in properties {
        let mut builder = LtlBuilder::new(eval, ctx);
        let neg_prop = builder.lower(root, true, &HashMap::new(), &[], 0)?;
        let prop_tab = build_tableau(neg_prop.clone());
        let prop_span = root.span().unwrap_or_default();
        let is_tautology = !tableau_has_accepting_scc(&prop_tab);
        if is_tautology && builder.case_no_match_checks.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Temporal formula is a tautology (its negation is unsatisfiable)."
                        .to_owned(),
                },
                prop_span,
            ));
        }
        lowered_props.push((
            prop_name,
            prop_span,
            builder,
            neg_prop,
            prop_tab,
            is_tautology,
        ));
    }

    if !temporal_assumptions.is_empty() {
        let mut assump_builder = LtlBuilder::new(eval, ctx);
        let mut assump_ltl = Ltl::True;
        for assumption in temporal_assumptions {
            let part = assump_builder.lower(assumption, false, &HashMap::new(), &[], 0)?;
            assump_ltl = if matches!(assump_ltl, Ltl::True) {
                part
            } else {
                Ltl::And(Box::new(assump_ltl), Box::new(part))
            };
        }
        let assump_tab = build_tableau(assump_ltl);
        if !tableau_has_accepting_scc(&assump_tab) {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Temporal formula is a tautology (its negation is unsatisfiable)."
                        .to_owned(),
                },
                temporal_assumptions[0].span().unwrap_or_default(),
            ));
        }
    }

    if graph.states.is_empty() || graph.init_indices.is_empty() {
        if let Some((_, span, ..)) = lowered_props
            .iter()
            .find(|(_, _, _, _, _, is_taut)| *is_taut)
        {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Temporal formula is a tautology (its negation is unsatisfiable)."
                        .to_owned(),
                },
                *span,
            ));
        }
        return Ok(None);
    }

    let fair_info = precompute_fairness(eval, ctx, graph, fairness, quantified_fairness)?;

    for (prop_name, prop_span, mut builder, neg_prop, prop_tab, is_tautology) in lowered_props {
        let mut assump_ltls = Vec::with_capacity(temporal_assumptions.len());
        for assumption in temporal_assumptions {
            assump_ltls.push(builder.lower(assumption, false, &HashMap::new(), &[], 0)?);
        }

        let state_atom_vals = evaluate_state_atoms(eval, ctx, graph, &builder.state_atoms)?;
        let edge_atom_vals =
            evaluate_edge_atoms(eval, ctx, graph, &builder.edge_atoms, &state_atom_vals)?;

        for (no_match_ltl, case_span) in builder.case_no_match_checks {
            let mut full_no_match = no_match_ltl;
            for assump in &assump_ltls {
                full_no_match = Ltl::And(Box::new(full_no_match), Box::new(assump.clone()));
            }
            let no_match_tab = build_tableau(full_no_match);
            if find_fair_accepting_lasso(
                graph,
                &fair_info,
                &no_match_tab,
                &state_atom_vals,
                &edge_atom_vals,
                allow_stutter,
            )
            .is_some()
            {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "CASE expression had no matching arm and no OTHER".to_owned(),
                    },
                    case_span,
                ));
            }
        }

        if is_tautology {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Temporal formula is a tautology (its negation is unsatisfiable)."
                        .to_owned(),
                },
                prop_span,
            ));
        }

        let tableau = if assump_ltls.is_empty() {
            prop_tab
        } else {
            let mut full_ltl = neg_prop;
            for assumption_ltl in assump_ltls {
                full_ltl = Ltl::And(Box::new(full_ltl), Box::new(assumption_ltl));
            }
            build_tableau(full_ltl)
        };

        if let Some((path_steps, loop_start, closing_edge)) = find_fair_accepting_lasso(
            graph,
            &fair_info,
            &tableau,
            &state_atom_vals,
            &edge_atom_vals,
            allow_stutter,
        ) {
            let mut trace = Vec::with_capacity(path_steps.len());
            for (step_idx, &(uid, e_idx)) in path_steps.iter().enumerate() {
                let action_label = if step_idx == 0 {
                    "Initial predicate".to_owned()
                } else {
                    let prev = path_steps[step_idx - 1].0;
                    if let Some(lbl) = graph.edge_labels.get(&(prev, uid, e_idx)) {
                        lbl.clone()
                    } else if e_idx.is_none() {
                        "Stuttering".to_owned()
                    } else {
                        "Action".to_owned()
                    }
                };
                trace.push(TraceState {
                    action_label,
                    state: graph.states[uid].clone(),
                });
            }
            let loop_action_label = closing_edge.map(|(u, v, e_idx)| {
                if let Some(lbl) = graph.edge_labels.get(&(u, v, e_idx)) {
                    lbl.clone()
                } else if e_idx.is_none() {
                    "Stuttering".to_owned()
                } else {
                    "Action".to_owned()
                }
            });
            return Ok(Some(Violation::Temporal {
                names: vec![prop_name.clone()],
                trace,
                loop_start,
                loop_action_label,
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
    enabled_scope: Option<(u32, u16)>,
    let_inst_seqs: Vec<u32>,
}

fn bind_liveness_pattern(
    pat: &eistla_ir::BinderPattern,
    elem: &Value,
    env: &mut HashMap<LocalId, Value>,
    span: Span,
    context: &str,
) -> EvalResult<()> {
    match pat {
        eistla_ir::BinderPattern::Single(id) => {
            env.insert(*id, elem.clone());
            Ok(())
        }
        eistla_ir::BinderPattern::Tuple(ids) => {
            if ids.is_empty() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message:
                            "Argument mismatch in operator application (empty tuple binder <<>>)"
                                .to_owned(),
                    },
                    span,
                ));
            }
            let Value::Seq(items) = elem else {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!("Tuple binder in {context} requires tuple"),
                    },
                    span,
                ));
            };
            if items.len() != ids.len() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!(
                            "Tuple binder arity mismatch in {context}: expected {}, got {}",
                            ids.len(),
                            items.len()
                        ),
                    },
                    span,
                ));
            }
            for (id, item) in ids.iter().zip(items.iter()) {
                env.insert(*id, item.clone());
            }
            Ok(())
        }
        eistla_ir::BinderPattern::NestedTuple(pats) => {
            if pats.is_empty() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message:
                            "Argument mismatch in operator application (empty tuple binder <<>>)"
                                .to_owned(),
                    },
                    span,
                ));
            }
            let Value::Seq(items) = elem else {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!("Tuple binder in {context} requires tuple"),
                    },
                    span,
                ));
            };
            if items.len() != pats.len() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: format!(
                            "Tuple binder arity mismatch in {context}: expected {}, got {}",
                            pats.len(),
                            items.len()
                        ),
                    },
                    span,
                ));
            }
            for (sub, item) in pats.iter().zip(items.iter()) {
                bind_liveness_pattern(sub, item, env, span, context)?;
            }
            Ok(())
        }
    }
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
    let_inst_seqs: &[u32],
    enabled_scope: Option<(u32, u16)>,
    out: &mut Vec<ConcreteFairness>,
    depth: usize,
) -> EvalResult<()> {
    if idx == binders.len() {
        return expand_quantified_fairness_scoped(
            hir,
            ctx,
            body,
            env,
            let_frames,
            let_inst_seqs,
            enabled_scope,
            out,
            depth,
        );
    }
    let bound_vec: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
    let set_expr = wrap_lets((*binders[idx].set).clone(), let_frames);
    let set_val = hir.eval_hir_with_locals(ctx, &set_expr, &[], None, false, &bound_vec)?;
    let elems = set_val.enumerate_at(binders[idx].span)?;
    for elem in elems {
        let mut child_env = env.clone();
        bind_liveness_pattern(
            &binders[idx].pattern,
            &elem,
            &mut child_env,
            binders[idx].span,
            "quantified fairness",
        )?;
        expand_fairness_quant_binders(
            hir,
            ctx,
            binders,
            idx + 1,
            body,
            &child_env,
            let_frames,
            let_inst_seqs,
            enabled_scope,
            out,
            depth,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn expand_quantified_fairness(
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    env: &HashMap<LocalId, Value>,
    let_frames: &[Vec<LocalOpDef>],
    out: &mut Vec<ConcreteFairness>,
    depth: usize,
) -> EvalResult<()> {
    expand_quantified_fairness_scoped(hir, ctx, expr, env, let_frames, &[], None, out, depth)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn expand_quantified_fairness_scoped(
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    env: &HashMap<LocalId, Value>,
    let_frames: &[Vec<LocalOpDef>],
    let_inst_seqs: &[u32],
    enabled_scope: Option<(u32, u16)>,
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
        HirExpr::EnabledScope {
            scope_id,
            body,
            num_vars,
            ..
        } => expand_quantified_fairness_scoped(
            hir,
            ctx,
            body,
            env,
            let_frames,
            let_inst_seqs,
            Some((*scope_id, *num_vars)),
            out,
            depth,
        ),
        HirExpr::WeakFairness { vars, action, .. } => {
            out.push(ConcreteFairness {
                is_strong: false,
                vars: wrap_lets(*vars.clone(), let_frames),
                action: wrap_lets(*action.clone(), let_frames),
                bound: env.iter().map(|(k, v)| (*k, v.clone())).collect(),
                enabled_scope,
                let_inst_seqs: let_inst_seqs.to_vec(),
            });
            Ok(())
        }
        HirExpr::StrongFairness { vars, action, .. } => {
            out.push(ConcreteFairness {
                is_strong: true,
                vars: wrap_lets(*vars.clone(), let_frames),
                action: wrap_lets(*action.clone(), let_frames),
                bound: env.iter().map(|(k, v)| (*k, v.clone())).collect(),
                enabled_scope,
                let_inst_seqs: let_inst_seqs.to_vec(),
            });
            Ok(())
        }
        HirExpr::And(items, _) => {
            for item in items {
                expand_quantified_fairness_scoped(
                    hir,
                    ctx,
                    item,
                    env,
                    let_frames,
                    let_inst_seqs,
                    enabled_scope,
                    out,
                    depth + 1,
                )?;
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
            let_inst_seqs,
            enabled_scope,
            out,
            depth + 1,
        ),
        HirExpr::OpCall { op, args, span } => {
            let resolved = ctx.resolve_op(*op);
            let skip = ctx.override_skip_args(*op);
            let eff_args = if skip > 0 {
                if args.len() < skip {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: format!(
                                "Operator `{}` expected at least {skip} arguments, got {}",
                                hir.spec().op(*op).name,
                                args.len()
                            ),
                        },
                        *span,
                    ));
                }
                &args[skip..]
            } else {
                args
            };
            let target = if resolved == *op
                && hir.spec().op(resolved).is_inst_wrapper
                && ctx.bypass_wrapper_override(*op)
            {
                unwrap_inst_wrapper_target(hir.spec(), resolved)
            } else {
                resolved
            };
            let op_def = hir.spec().op(target);
            let OpBody::Expr(inner) = &op_def.body else {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Unsupported fairness formula operator".to_owned(),
                    },
                    *span,
                ));
            };
            let spec = hir.spec();
            let resolve_op = |op_id| ctx.resolve_op(op_id);
            let mut child_env = env.clone();
            let mut extra_defs = Vec::new();
            let bound_vec: Vec<(LocalId, Value)> =
                env.iter().map(|(k, v)| (*k, v.clone())).collect();
            for (param, arg) in op_def.params.iter().zip(eff_args.iter()) {
                if param.arity > 0 {
                    extra_defs.push(callable_arg_to_local_def(
                        spec,
                        &resolve_op,
                        param,
                        arg,
                        let_frames,
                        *span,
                    ));
                    continue;
                }
                let arg_expr = wrap_lets(arg.clone(), let_frames);
                if expr_level_with_lets(
                    spec,
                    ctx,
                    arg,
                    let_frames,
                    &mut Vec::new(),
                    &mut Vec::new(),
                ) == OpLevel::Constant
                {
                    let val =
                        hir.eval_hir_with_locals(ctx, &arg_expr, &[], None, false, &bound_vec)?;
                    child_env.insert(param.local, val);
                } else {
                    extra_defs.push(LocalOpDef {
                        local: param.local,
                        name: param.name.clone(),
                        params: Vec::new(),
                        body: arg_expr,
                        span: *span,
                    });
                }
            }
            let callee_frames = if extra_defs.is_empty() {
                Vec::new()
            } else {
                vec![extra_defs]
            };
            expand_quantified_fairness_scoped(
                hir,
                ctx,
                inner,
                &child_env,
                &callee_frames,
                let_inst_seqs,
                enabled_scope,
                out,
                depth + 1,
            )
            .map_err(|e| e.with_frame(op_def.name.clone(), *span))
        }
        HirExpr::Let {
            defs,
            body,
            inst_seqs,
            ..
        } => {
            let mut child_frames = let_frames.to_vec();
            child_frames.push(defs.clone());
            let mut next_seqs = let_inst_seqs.to_vec();
            next_seqs.extend_from_slice(inst_seqs);
            let _let_guard = (!inst_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(inst_seqs));
            expand_quantified_fairness_scoped(
                hir,
                ctx,
                body,
                env,
                &child_frames,
                &next_seqs,
                enabled_scope,
                out,
                depth + 1,
            )
        }
        HirExpr::LocalVar { local, span } => expand_fairness_let_ref(
            hir,
            ctx,
            *local,
            &[],
            *span,
            env,
            let_frames,
            let_inst_seqs,
            enabled_scope,
            out,
            depth,
        ),
        HirExpr::LocalCall { local, args, span } => expand_fairness_let_ref(
            hir,
            ctx,
            *local,
            args,
            *span,
            env,
            let_frames,
            let_inst_seqs,
            enabled_scope,
            out,
            depth,
        ),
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
    let_inst_seqs: &[u32],
    enabled_scope: Option<(u32, u16)>,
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
        let spec = hir.spec();
        let resolve_op = |op_id| ctx.resolve_op(op_id);
        let mut child_env = env.clone();
        let mut extra_defs = Vec::new();
        if !def.params.is_empty() {
            let bound_vec: Vec<(LocalId, Value)> =
                env.iter().map(|(k, v)| (*k, v.clone())).collect();
            for (param, arg) in def.params.iter().zip(args.iter()) {
                if param.arity > 0 {
                    extra_defs.push(callable_arg_to_local_def(
                        spec,
                        &resolve_op,
                        param,
                        arg,
                        let_frames,
                        span,
                    ));
                    continue;
                }
                let arg_expr = wrap_lets(arg.clone(), let_frames);
                if expr_level_with_lets(
                    spec,
                    ctx,
                    arg,
                    let_frames,
                    &mut Vec::new(),
                    &mut Vec::new(),
                ) == OpLevel::Constant
                {
                    let val =
                        hir.eval_hir_with_locals(ctx, &arg_expr, &[], None, false, &bound_vec)?;
                    child_env.insert(param.local, val);
                } else {
                    extra_defs.push(LocalOpDef {
                        local: param.local,
                        name: param.name.clone(),
                        params: Vec::new(),
                        body: arg_expr,
                        span,
                    });
                }
            }
        }
        let mut target_frames = let_frames[..=idx].to_vec();
        if !extra_defs.is_empty() {
            target_frames.push(extra_defs);
        }
        return expand_quantified_fairness_scoped(
            hir,
            ctx,
            &def.body,
            &child_env,
            &target_frames,
            let_inst_seqs,
            enabled_scope,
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
            enabled_scope: None,
            let_inst_seqs: Vec::new(),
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
        .map(|f| {
            let angle = make_angle_action(&f.action, &f.vars);
            if let Some((scope_id, num_vars)) = f.enabled_scope {
                HirExpr::EnabledScope {
                    scope_id,
                    body: Box::new(angle),
                    num_vars,
                    span: f.action.span().unwrap_or_default(),
                }
            } else {
                angle
            }
        })
        .collect();

    let mut enabled = vec![vec![false; k]; graph.states.len()];
    for (u, state) in graph.states.iter().enumerate() {
        for (f, (cf, angle)) in concrete.iter().zip(angle_actions.iter()).enumerate() {
            let _let_guard =
                (!cf.let_inst_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(&cf.let_inst_seqs));
            enabled[u][f] = if cf.bound.is_empty() {
                eval.check_enabled(ctx, angle, state)
                    .map_err(EvalError::with_liveness_runtime_err)?
            } else {
                hir.check_enabled_with_locals(ctx, angle, state, &cf.bound)
                    .map_err(EvalError::with_liveness_runtime_err)?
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
                    if !cf.is_strong && !enabled[u][f] {
                        continue;
                    }
                    let _let_guard = (!cf.let_inst_seqs.is_empty())
                        .then(|| SolverLetSeqsGuard::push(&cf.let_inst_seqs));
                    if !eval_edge_vars_eq(eval, &hir, ctx, &cf.vars, &cf.bound, state_u, state_v)?
                        && eval_edge_action(
                            eval, &hir, ctx, &cf.action, &cf.bound, state_u, state_v,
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
            lhs: Box::new(vars.clone()),
            rhs: Box::new(HirExpr::Prime(Box::new(vars.clone()), sp)),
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

#[derive(Clone)]
enum EdgePred {
    BoxAction {
        action: HirExpr,
        vars: HirExpr,
        bound: Vec<(LocalId, Value)>,
        let_inst_seqs: Vec<u32>,
    },
    AngleAction {
        action: HirExpr,
        vars: HirExpr,
        bound: Vec<(LocalId, Value)>,
        let_inst_seqs: Vec<u32>,
        wf_enabled_atom: Option<usize>,
    },
    Action {
        action: HirExpr,
        bound: Vec<(LocalId, Value)>,
        let_inst_seqs: Vec<u32>,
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
                inst_seqs: Vec::new(),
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
    ctx: &dyn EvalContext,
    op: OpId,
    visited_ops: &mut Vec<OpId>,
) -> OpLevel {
    let r = ctx.resolve_op(op);
    if ctx.const_op_override(r).is_some() || ctx.resolve_op_builtin(r).is_some() {
        return OpLevel::Constant;
    }
    let target = if r == op && spec.op(r).is_inst_wrapper && ctx.bypass_wrapper_override(op) {
        unwrap_inst_wrapper_target(spec, r)
    } else {
        r
    };
    let op_def = spec.op(target);
    if let OpBody::Expr(b) = &op_def.body {
        if visited_ops.contains(&target) {
            OpLevel::Constant
        } else {
            visited_ops.push(target);
            let lvl = expr_level_with_lets(spec, ctx, b, &[], visited_ops, &mut Vec::new());
            visited_ops.pop();
            lvl
        }
    } else {
        op_def.level
    }
}

fn mask_shadowed_targets(
    targets: &[Option<LocalId>],
    shadowed: &[LocalId],
) -> Vec<Option<LocalId>> {
    if shadowed.is_empty() {
        return targets.to_vec();
    }
    targets
        .iter()
        .map(|t| t.filter(|id| !shadowed.contains(id)))
        .collect()
}

fn push_binder_pattern_locals(pat: &eistla_ir::BinderPattern, out: &mut Vec<LocalId>) {
    match pat {
        eistla_ir::BinderPattern::Single(id) => {
            if !out.contains(id) {
                out.push(*id);
            }
        }
        eistla_ir::BinderPattern::Tuple(ids) => {
            for id in ids {
                if !out.contains(id) {
                    out.push(*id);
                }
            }
        }
        eistla_ir::BinderPattern::NestedTuple(pats) => {
            for p in pats {
                push_binder_pattern_locals(p, out);
            }
        }
    }
}

fn extend_non_let_locals(non_let_locals: &[LocalId], added: &[LocalId]) -> Vec<LocalId> {
    let mut out = non_let_locals.to_vec();
    for id in added {
        if !out.contains(id) {
            out.push(*id);
        }
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn collect_expr_used_param_locals(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    targets: &[Option<LocalId>],
    non_let_locals: &[LocalId],
    used: &mut [bool],
    let_frames: &[Vec<LocalOpDef>],
    visited_ops: &mut Vec<OpId>,
    visited_locals: &mut Vec<LocalId>,
) {
    match expr {
        HirExpr::LocalVar { local, .. } => {
            if let Some(pos) = targets.iter().rposition(|t| *t == Some(*local)) {
                used[pos] = true;
            }
        }
        HirExpr::LocalCall { local, args, .. } => {
            if let Some(pos) = targets.iter().rposition(|t| *t == Some(*local)) {
                used[pos] = true;
            }
            let sub_used: Option<Vec<bool>> = if non_let_locals.contains(local) {
                None
            } else if let Some((idx, def)) = find_let_def(let_frames, *local)
                && !visited_locals.contains(local)
                && args.len() == def.params.len()
            {
                let sub_param_locals: Vec<LocalId> = def.params.iter().map(|p| p.local).collect();
                let sub_targets: Vec<Option<LocalId>> =
                    sub_param_locals.iter().copied().map(Some).collect();
                let mut sub_flags = vec![false; def.params.len()];
                visited_locals.push(*local);
                collect_expr_used_param_locals(
                    spec,
                    ctx,
                    &def.body,
                    &sub_targets,
                    &sub_param_locals,
                    &mut sub_flags,
                    &let_frames[..=idx],
                    visited_ops,
                    visited_locals,
                );
                visited_locals.pop();
                Some(sub_flags)
            } else {
                None
            };
            for (i, a) in args.iter().enumerate() {
                if sub_used.as_ref().is_none_or(|f| f[i]) {
                    collect_expr_used_param_locals(
                        spec,
                        ctx,
                        a,
                        targets,
                        non_let_locals,
                        used,
                        let_frames,
                        visited_ops,
                        visited_locals,
                    );
                }
            }
        }
        HirExpr::Let { defs, body, .. } => {
            let mut child_frames = let_frames.to_vec();
            child_frames.push(defs.clone());
            let def_locals: Vec<LocalId> = defs.iter().map(|d| d.local).collect();
            let mut child_targets = mask_shadowed_targets(targets, &def_locals);
            let child_non_let: Vec<LocalId> = non_let_locals
                .iter()
                .copied()
                .filter(|id| !def_locals.contains(id))
                .collect();
            let base = child_targets.len();
            for &lid in &def_locals {
                child_targets.push(Some(lid));
            }
            let mut child_used = vec![false; child_targets.len()];
            child_used[..used.len()].copy_from_slice(used);
            collect_expr_used_param_locals(
                spec,
                ctx,
                body,
                &child_targets,
                &child_non_let,
                &mut child_used,
                &child_frames,
                visited_ops,
                visited_locals,
            );
            let mut scanned = vec![false; defs.len()];
            loop {
                let mut progressed = false;
                for (i, d) in defs.iter().enumerate() {
                    if child_used[base + i] && !scanned[i] {
                        scanned[i] = true;
                        progressed = true;
                        let d_param_locals: Vec<LocalId> =
                            d.params.iter().map(|p| p.local).collect();
                        let d_targets = mask_shadowed_targets(&child_targets, &d_param_locals);
                        let d_non_let = extend_non_let_locals(&child_non_let, &d_param_locals);
                        collect_expr_used_param_locals(
                            spec,
                            ctx,
                            &d.body,
                            &d_targets,
                            &d_non_let,
                            &mut child_used,
                            &child_frames,
                            visited_ops,
                            visited_locals,
                        );
                    }
                }
                if !progressed {
                    break;
                }
            }
            used.copy_from_slice(&child_used[..used.len()]);
        }
        HirExpr::Lambda { params, body, .. }
        | HirExpr::TempForall {
            vars: params, body, ..
        }
        | HirExpr::TempExists {
            vars: params, body, ..
        } => {
            let sub_targets = mask_shadowed_targets(targets, params);
            let sub_non_let = extend_non_let_locals(non_let_locals, params);
            collect_expr_used_param_locals(
                spec,
                ctx,
                body,
                &sub_targets,
                &sub_non_let,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
        }
        HirExpr::Forall { binders, body, .. }
        | HirExpr::Exists { binders, body, .. }
        | HirExpr::SetMap {
            binders,
            expr: body,
            ..
        }
        | HirExpr::FuncCtor { binders, body, .. } => {
            let mut cur_targets = targets.to_vec();
            let mut cur_non_let = non_let_locals.to_vec();
            for b in binders {
                collect_expr_used_param_locals(
                    spec,
                    ctx,
                    &b.set,
                    &cur_targets,
                    &cur_non_let,
                    used,
                    let_frames,
                    visited_ops,
                    visited_locals,
                );
                let mut pat_locals = Vec::new();
                push_binder_pattern_locals(&b.pattern, &mut pat_locals);
                cur_targets = mask_shadowed_targets(&cur_targets, &pat_locals);
                cur_non_let = extend_non_let_locals(&cur_non_let, &pat_locals);
            }
            collect_expr_used_param_locals(
                spec,
                ctx,
                body,
                &cur_targets,
                &cur_non_let,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
        }
        HirExpr::RecFunc {
            self_local,
            binders,
            body,
            ..
        } => {
            for b in binders {
                collect_expr_used_param_locals(
                    spec,
                    ctx,
                    &b.set,
                    targets,
                    non_let_locals,
                    used,
                    let_frames,
                    visited_ops,
                    visited_locals,
                );
            }
            let mut bound = vec![*self_local];
            for b in binders {
                push_binder_pattern_locals(&b.pattern, &mut bound);
            }
            let sub_targets = mask_shadowed_targets(targets, &bound);
            let sub_non_let = extend_non_let_locals(non_let_locals, &bound);
            collect_expr_used_param_locals(
                spec,
                ctx,
                body,
                &sub_targets,
                &sub_non_let,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
        }
        HirExpr::Choose { binder, body, .. }
        | HirExpr::SetFilter {
            binder, pred: body, ..
        } => {
            collect_expr_used_param_locals(
                spec,
                ctx,
                &binder.set,
                targets,
                non_let_locals,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
            let mut pat_locals = Vec::new();
            push_binder_pattern_locals(&binder.pattern, &mut pat_locals);
            let sub_targets = mask_shadowed_targets(targets, &pat_locals);
            let sub_non_let = extend_non_let_locals(non_let_locals, &pat_locals);
            collect_expr_used_param_locals(
                spec,
                ctx,
                body,
                &sub_targets,
                &sub_non_let,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
        }
        HirExpr::Except { base, updates, .. } => {
            collect_expr_used_param_locals(
                spec,
                ctx,
                base,
                targets,
                non_let_locals,
                used,
                let_frames,
                visited_ops,
                visited_locals,
            );
            for u in updates {
                for step in &u.path {
                    if let eistla_ir::ExceptStep::Index(es) = step {
                        for e in es {
                            collect_expr_used_param_locals(
                                spec,
                                ctx,
                                e,
                                targets,
                                non_let_locals,
                                used,
                                let_frames,
                                visited_ops,
                                visited_locals,
                            );
                        }
                    }
                }
                let at = [u.at_local];
                let sub_targets = mask_shadowed_targets(targets, &at);
                let sub_non_let = extend_non_let_locals(non_let_locals, &at);
                collect_expr_used_param_locals(
                    spec,
                    ctx,
                    &u.value,
                    &sub_targets,
                    &sub_non_let,
                    used,
                    let_frames,
                    visited_ops,
                    visited_locals,
                );
            }
        }
        HirExpr::OpCall { op, args, .. } => {
            let sub_used = op_used_param_flags(spec, ctx, *op, args.len(), visited_ops);
            for (i, a) in args.iter().enumerate() {
                if sub_used.get(i).copied().unwrap_or(true) {
                    collect_expr_used_param_locals(
                        spec,
                        ctx,
                        a,
                        targets,
                        non_let_locals,
                        used,
                        let_frames,
                        visited_ops,
                        visited_locals,
                    );
                }
            }
        }
        _ => {
            expr.visit_children(&mut |c| {
                collect_expr_used_param_locals(
                    spec,
                    ctx,
                    c,
                    targets,
                    non_let_locals,
                    used,
                    let_frames,
                    visited_ops,
                    visited_locals,
                );
            });
        }
    }
}

fn op_used_param_flags(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    op: OpId,
    arg_len: usize,
    visited_ops: &mut Vec<OpId>,
) -> Vec<bool> {
    let r = ctx.resolve_op(op);
    if ctx.const_op_override(r).is_some() {
        return vec![false; arg_len];
    }
    if ctx.resolve_op_builtin(r).is_some() {
        let skip = ctx.override_skip_args(op);
        let eff_skip = if skip > 0 {
            skip
        } else {
            usize::from(spec.op(op).inst_extra_params)
        };
        return (0..arg_len).map(|i| i >= eff_skip).collect();
    }
    let eff_skip = if r == op {
        0
    } else {
        let skip = ctx.override_skip_args(op);
        if skip > 0 {
            skip
        } else {
            usize::from(spec.op(op).inst_extra_params)
        }
    };
    if arg_len < eff_skip {
        return vec![true; arg_len];
    }
    let target = if r == op && spec.op(r).is_inst_wrapper && ctx.bypass_wrapper_override(op) {
        unwrap_inst_wrapper_target(spec, r)
    } else {
        r
    };
    let op_def = spec.op(target);
    let explicit_arg_len = arg_len - eff_skip;
    if op_def.params.len() != explicit_arg_len {
        return vec![true; arg_len];
    }
    let mut all_used = vec![false; arg_len];
    match &op_def.body {
        OpBody::Expr(b) => {
            if visited_ops.contains(&target) {
                all_used[eff_skip..].fill(true);
                return all_used;
            }
            let param_locals: Vec<LocalId> = op_def.params.iter().map(|p| p.local).collect();
            let targets: Vec<Option<LocalId>> = param_locals.iter().copied().map(Some).collect();
            visited_ops.push(target);
            collect_expr_used_param_locals(
                spec,
                ctx,
                b,
                &targets,
                &param_locals,
                &mut all_used[eff_skip..],
                &[],
                visited_ops,
                &mut Vec::new(),
            );
            visited_ops.pop();
        }
        OpBody::Constant(_) | OpBody::Extern(_) => {
            all_used[eff_skip..].fill(true);
        }
    }
    all_used
}

fn let_def_level_with_lets(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    local: LocalId,
    args: Option<&[HirExpr]>,
    let_frames: &[Vec<LocalOpDef>],
    visited_ops: &mut Vec<OpId>,
    visited_locals: &mut Vec<LocalId>,
) -> OpLevel {
    let found_def = find_let_def(let_frames, local);
    let used_flags: Option<Vec<bool>> = match (args, found_def) {
        (Some(xs), Some((idx, def)))
            if xs.len() == def.params.len() && !visited_locals.contains(&local) =>
        {
            let param_locals: Vec<LocalId> = def.params.iter().map(|p| p.local).collect();
            let targets: Vec<Option<LocalId>> = param_locals.iter().copied().map(Some).collect();
            let mut used = vec![false; def.params.len()];
            visited_locals.push(local);
            collect_expr_used_param_locals(
                spec,
                ctx,
                &def.body,
                &targets,
                &param_locals,
                &mut used,
                &let_frames[..=idx],
                visited_ops,
                visited_locals,
            );
            visited_locals.pop();
            Some(used)
        }
        _ => None,
    };
    let mut lvl = args.map_or(OpLevel::Constant, |xs| {
        xs.iter()
            .enumerate()
            .filter(|(i, _)| used_flags.as_ref().is_none_or(|f| f[*i]))
            .map(|(_, a)| {
                expr_level_with_lets(spec, ctx, a, let_frames, visited_ops, visited_locals)
            })
            .max()
            .unwrap_or(OpLevel::Constant)
    });
    if let Some((idx, def)) = found_def
        && (args.is_some() || def.params.is_empty())
        && !visited_locals.contains(&local)
    {
        let body_frames = &let_frames[..=idx];
        let param_collision = args.is_some()
            && !def.params.is_empty()
            && body_frames.iter().any(|frame| {
                frame
                    .iter()
                    .any(|d| def.params.iter().any(|p| p.local == d.local))
            });
        let filtered_frames: Vec<Vec<LocalOpDef>>;
        let eff_frames: &[Vec<LocalOpDef>] = if param_collision {
            filtered_frames = body_frames
                .iter()
                .map(|frame| {
                    frame
                        .iter()
                        .filter(|d| !def.params.iter().any(|p| p.local == d.local))
                        .cloned()
                        .collect()
                })
                .collect();
            &filtered_frames
        } else {
            body_frames
        };
        visited_locals.push(local);
        lvl = lvl.max(expr_level_with_lets(
            spec,
            ctx,
            &def.body,
            eff_frames,
            visited_ops,
            visited_locals,
        ));
        visited_locals.pop();
    }
    lvl
}

fn expr_level_with_lets(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    let_frames: &[Vec<LocalOpDef>],
    visited_ops: &mut Vec<OpId>,
    visited_locals: &mut Vec<LocalId>,
) -> OpLevel {
    match expr {
        HirExpr::Always(..)
        | HirExpr::Eventually(..)
        | HirExpr::LeadsTo(..)
        | HirExpr::WhilePlus(..)
        | HirExpr::TempForall { .. }
        | HirExpr::TempExists { .. }
        | HirExpr::BoxAction { .. }
        | HirExpr::AngleAction { .. }
        | HirExpr::WeakFairness { .. }
        | HirExpr::StrongFairness { .. }
        | HirExpr::Builtin {
            op: BuiltinOp::RTBound | BuiltinOp::RTnow,
            ..
        } => OpLevel::Temporal,
        HirExpr::Enabled(..) | HirExpr::StateVar { .. } => OpLevel::State,
        HirExpr::EnabledScope { body, .. } => {
            expr_level_with_lets(spec, ctx, body, let_frames, visited_ops, visited_locals)
        }
        HirExpr::EnabledVar { unprimed, .. } => {
            expr_level_with_lets(spec, ctx, unprimed, let_frames, visited_ops, visited_locals)
        }
        HirExpr::Prime(..) | HirExpr::Unchanged(..) | HirExpr::ActionCompose(..) => OpLevel::Action,
        HirExpr::Bool(_)
        | HirExpr::Int(_)
        | HirExpr::Real(_, _)
        | HirExpr::Str(_)
        | HirExpr::BuiltinSet(_)
        | HirExpr::Unbounded(_) => OpLevel::Constant,
        HirExpr::LocalVar { local, .. } => let_def_level_with_lets(
            spec,
            ctx,
            *local,
            None,
            let_frames,
            visited_ops,
            visited_locals,
        ),
        HirExpr::LocalCall { local, args, .. } => let_def_level_with_lets(
            spec,
            ctx,
            *local,
            Some(args),
            let_frames,
            visited_ops,
            visited_locals,
        ),
        HirExpr::Let { defs, body, .. } => {
            let mut child = let_frames.to_vec();
            child.push(defs.clone());
            expr_level_with_lets(spec, ctx, body, &child, visited_ops, visited_locals)
        }
        HirExpr::OpCall { op, args, .. } => {
            let used_flags = op_used_param_flags(spec, ctx, *op, args.len(), visited_ops);
            let arg_max = args
                .iter()
                .enumerate()
                .filter(|(i, _)| used_flags.get(*i).copied().unwrap_or(true))
                .map(|(_, a)| {
                    expr_level_with_lets(spec, ctx, a, let_frames, visited_ops, visited_locals)
                })
                .max()
                .unwrap_or(OpLevel::Constant);
            arg_max.max(op_def_level_with_lets(spec, ctx, *op, visited_ops))
        }
        HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
            op_def_level_with_lets(spec, ctx, *op, visited_ops)
        }
        _ => {
            let mut lvl = OpLevel::Constant;
            expr.visit_children(&mut |c| {
                lvl = lvl.max(expr_level_with_lets(
                    spec,
                    ctx,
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

fn wrap_lets_for_local_def(
    src_def: &LocalOpDef,
    frames: &[Vec<LocalOpDef>],
    src_idx: usize,
) -> HirExpr {
    let is_self_rec = src_def.body.uses_local(src_def.local);
    let mut expr = src_def.body.clone();
    for (idx, defs) in frames[..=src_idx].iter().enumerate().rev() {
        let filtered: Vec<LocalOpDef> = defs
            .iter()
            .filter(|d| {
                if src_def.params.iter().any(|p| p.local == d.local) {
                    return false;
                }
                if idx == src_idx && d.local == src_def.local && !is_self_rec {
                    return false;
                }
                true
            })
            .cloned()
            .collect();
        if !filtered.is_empty() {
            let span = expr.span().unwrap_or_default();
            expr = HirExpr::Let {
                defs: filtered,
                body: Box::new(expr),
                inst_seqs: Vec::new(),
                span,
            };
        }
    }
    expr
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
                body: wrap_lets_for_local_def(src_def, caller_frames, src_idx),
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

type StateAtomEntry = (HirExpr, Vec<(LocalId, Value)>, Vec<u32>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModalKind {
    None {
        leading_not_odd: bool,
    },
    PendingBox {
        not_parity: u8,
        parent_not_odd: bool,
        crossed_combinator: bool,
    },
    PendingEv {
        not_parity: u8,
        parent_not_odd: bool,
        crossed_combinator: bool,
    },
    InBoxEv {
        crossed_combinator: bool,
    },
    InEvBox {
        crossed_combinator: bool,
    },
    TemporalOp,
    NestedTemporal,
    LockedOut,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LtlModalCtx {
    kind: ModalKind,
    crossed_modal: bool,
}

impl LtlModalCtx {
    const ROOT: Self = Self {
        kind: ModalKind::None {
            leading_not_odd: false,
        },
        crossed_modal: false,
    };

    const fn allows_active_let_const(self) -> bool {
        matches!(
            self.kind,
            ModalKind::InBoxEv { .. }
                | ModalKind::InEvBox { .. }
                | ModalKind::PendingBox {
                    crossed_combinator: true,
                    ..
                }
                | ModalKind::PendingEv {
                    crossed_combinator: true,
                    ..
                }
                | ModalKind::TemporalOp
        )
    }

    const fn is_direct_boxev_or_evbox(self) -> bool {
        matches!(
            self.kind,
            ModalKind::InBoxEv {
                crossed_combinator: false
            } | ModalKind::InEvBox {
                crossed_combinator: false
            }
        )
    }

    const fn propagate_into_combinator(self) -> Self {
        Self {
            kind: match self.kind {
                ModalKind::None { leading_not_odd } => ModalKind::None { leading_not_odd },
                ModalKind::PendingBox {
                    not_parity,
                    parent_not_odd,
                    ..
                } => ModalKind::PendingBox {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                },
                ModalKind::PendingEv {
                    not_parity,
                    parent_not_odd,
                    ..
                } => ModalKind::PendingEv {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                },
                ModalKind::InBoxEv { .. } => ModalKind::InBoxEv {
                    crossed_combinator: true,
                },
                ModalKind::InEvBox { .. } => ModalKind::InEvBox {
                    crossed_combinator: true,
                },
                ModalKind::TemporalOp => ModalKind::TemporalOp,
                ModalKind::NestedTemporal => ModalKind::NestedTemporal,
                ModalKind::LockedOut => ModalKind::LockedOut,
            },
            crossed_modal: self.crossed_modal,
        }
    }

    const fn into_implies_lhs(self) -> Self {
        Self {
            kind: match self.kind {
                ModalKind::None { leading_not_odd } => ModalKind::None {
                    leading_not_odd: !leading_not_odd,
                },
                ModalKind::LockedOut => ModalKind::LockedOut,
                ModalKind::NestedTemporal => ModalKind::NestedTemporal,
                ModalKind::PendingBox { .. }
                | ModalKind::PendingEv { .. }
                | ModalKind::InBoxEv { .. }
                | ModalKind::InEvBox { .. }
                | ModalKind::TemporalOp => ModalKind::TemporalOp,
            },
            crossed_modal: self.crossed_modal,
        }
    }

    const fn after_always(self) -> Self {
        Self {
            kind: match self.kind {
                ModalKind::None { leading_not_odd } => ModalKind::PendingBox {
                    not_parity: 0,
                    parent_not_odd: leading_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingBox {
                    not_parity: 0,
                    parent_not_odd,
                    crossed_combinator: false,
                } => ModalKind::PendingBox {
                    not_parity: 0,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingBox {
                    not_parity: 1,
                    parent_not_odd: false,
                    crossed_combinator: false,
                }
                | ModalKind::PendingEv {
                    not_parity: 0,
                    crossed_combinator: false,
                    ..
                }
                | ModalKind::InEvBox {
                    crossed_combinator: false,
                } => ModalKind::InEvBox {
                    crossed_combinator: false,
                },
                ModalKind::PendingBox {
                    not_parity: 1,
                    parent_not_odd: true,
                    ..
                }
                | ModalKind::LockedOut => ModalKind::LockedOut,
                ModalKind::PendingBox { .. }
                | ModalKind::PendingEv { .. }
                | ModalKind::InBoxEv { .. }
                | ModalKind::InEvBox { .. }
                | ModalKind::TemporalOp
                | ModalKind::NestedTemporal => ModalKind::NestedTemporal,
            },
            crossed_modal: true,
        }
    }

    const fn after_eventually(self) -> Self {
        Self {
            kind: match self.kind {
                ModalKind::None { leading_not_odd } => ModalKind::PendingEv {
                    not_parity: 0,
                    parent_not_odd: leading_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingEv {
                    not_parity: 0,
                    parent_not_odd,
                    crossed_combinator: false,
                } => ModalKind::PendingEv {
                    not_parity: 0,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingEv {
                    not_parity: 1,
                    parent_not_odd: false,
                    crossed_combinator: false,
                }
                | ModalKind::PendingBox {
                    not_parity: 0,
                    crossed_combinator: false,
                    ..
                }
                | ModalKind::InBoxEv {
                    crossed_combinator: false,
                } => ModalKind::InBoxEv {
                    crossed_combinator: false,
                },
                ModalKind::PendingEv {
                    not_parity: 1,
                    parent_not_odd: true,
                    ..
                }
                | ModalKind::LockedOut => ModalKind::LockedOut,
                ModalKind::PendingBox { .. }
                | ModalKind::PendingEv { .. }
                | ModalKind::InEvBox { .. }
                | ModalKind::InBoxEv { .. }
                | ModalKind::TemporalOp
                | ModalKind::NestedTemporal => ModalKind::NestedTemporal,
            },
            crossed_modal: true,
        }
    }

    const fn after_not(self) -> Self {
        Self {
            kind: match self.kind {
                ModalKind::None { leading_not_odd } => ModalKind::None {
                    leading_not_odd: !leading_not_odd,
                },
                ModalKind::PendingBox {
                    not_parity: 0 | 2,
                    parent_not_odd,
                    crossed_combinator: false,
                } => ModalKind::PendingBox {
                    not_parity: 1,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingBox {
                    parent_not_odd,
                    crossed_combinator: false,
                    ..
                } => ModalKind::PendingBox {
                    not_parity: 2,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingBox {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                } => ModalKind::PendingBox {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                },
                ModalKind::PendingEv {
                    not_parity: 0 | 2,
                    parent_not_odd,
                    crossed_combinator: false,
                } => ModalKind::PendingEv {
                    not_parity: 1,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingEv {
                    parent_not_odd,
                    crossed_combinator: false,
                    ..
                } => ModalKind::PendingEv {
                    not_parity: 2,
                    parent_not_odd,
                    crossed_combinator: false,
                },
                ModalKind::PendingEv {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                } => ModalKind::PendingEv {
                    not_parity,
                    parent_not_odd,
                    crossed_combinator: true,
                },
                ModalKind::InBoxEv { .. } => ModalKind::InBoxEv {
                    crossed_combinator: true,
                },
                ModalKind::InEvBox { .. } => ModalKind::InEvBox {
                    crossed_combinator: true,
                },
                ModalKind::TemporalOp => ModalKind::TemporalOp,
                ModalKind::NestedTemporal => ModalKind::NestedTemporal,
                ModalKind::LockedOut => ModalKind::LockedOut,
            },
            crossed_modal: self.crossed_modal,
        }
    }

    const fn enter_temporal_op() -> Self {
        Self {
            kind: ModalKind::TemporalOp,
            crossed_modal: true,
        }
    }
}

struct LtlBuilder<'a> {
    eval: &'a dyn SpecEvaluator,
    ctx: &'a dyn EvalContext,
    hir: HirEvaluator,
    state_atoms: Vec<StateAtomEntry>,
    edge_atoms: Vec<EdgePred>,
    case_no_match_checks: Vec<(Ltl, Span)>,
    next_until_id: usize,
    active_enabled_scope: Option<(u32, u16)>,
    active_let_inst_seqs: Vec<u32>,
}

impl<'a> LtlBuilder<'a> {
    fn new(eval: &'a dyn SpecEvaluator, ctx: &'a dyn EvalContext) -> Self {
        Self {
            eval,
            ctx,
            hir: HirEvaluator::new(Arc::new(eval.spec().clone())),
            state_atoms: Vec::new(),
            edge_atoms: Vec::new(),
            case_no_match_checks: Vec::new(),
            next_until_id: 0,
            active_enabled_scope: None,
            active_let_inst_seqs: Vec::new(),
        }
    }

    fn collect_direct_let_inst_seqs(mut expr: &HirExpr, out: &mut Vec<u32>) {
        while let HirExpr::Let {
            body, inst_seqs, ..
        } = expr
        {
            for &seq in inst_seqs {
                if !out.contains(&seq) {
                    out.push(seq);
                }
            }
            expr = body;
        }
    }

    fn expr_uses_active_let_inst_op(
        &self,
        spec: &CompiledSpec,
        expr: &HirExpr,
        let_frames: &[Vec<LocalOpDef>],
    ) -> bool {
        struct Walker<'a> {
            spec: &'a CompiledSpec,
            ctx: &'a dyn EvalContext,
            active_seqs: &'a [u32],
            visited_ops: HashSet<OpId>,
            visited_locals: HashSet<LocalId>,
        }
        impl Walker<'_> {
            fn uses(&mut self, expr: &HirExpr, frames: &[Vec<LocalOpDef>]) -> bool {
                match expr {
                    HirExpr::OpCall { op, args, .. } => {
                        args.iter().any(|a| self.uses(a, frames)) || self.op_uses(*op)
                    }
                    HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => self.op_uses(*op),
                    HirExpr::LocalVar { local, .. } => self.local_uses(*local, frames),
                    HirExpr::LocalCall { local, args, .. } => {
                        args.iter().any(|a| self.uses(a, frames)) || self.local_uses(*local, frames)
                    }
                    HirExpr::Let { defs, body, .. } => {
                        let mut child = frames.to_vec();
                        child.push(defs.clone());
                        self.uses(body, &child)
                    }
                    _ => {
                        let mut found = false;
                        expr.visit_children(&mut |c| {
                            if !found && self.uses(c, frames) {
                                found = true;
                            }
                        });
                        found
                    }
                }
            }

            fn local_uses(&mut self, local: LocalId, frames: &[Vec<LocalOpDef>]) -> bool {
                if let Some((idx, def)) = find_let_def(frames, local)
                    && self.visited_locals.insert(local)
                {
                    return self.uses(&def.body, &frames[..=idx]);
                }
                false
            }

            fn op_uses(&mut self, op: OpId) -> bool {
                if self
                    .ctx
                    .dynamic_let_bypass_seq(op)
                    .is_some_and(|s| self.active_seqs.contains(&s))
                {
                    return true;
                }
                let r = self.ctx.resolve_op(op);
                let target = if r == op && self.spec.op(r).is_inst_wrapper {
                    unwrap_inst_wrapper_target(self.spec, r)
                } else {
                    r
                };
                if let OpBody::Expr(b) = &self.spec.op(target).body
                    && self.visited_ops.insert(target)
                {
                    return self.uses(b, &[]);
                }
                false
            }
        }
        Walker {
            spec,
            ctx: self.ctx,
            active_seqs: &self.active_let_inst_seqs,
            visited_ops: HashSet::new(),
            visited_locals: HashSet::new(),
        }
        .uses(expr, let_frames)
    }

    fn try_eval_pure_const_bool(
        &self,
        expr: &HirExpr,
        env: &HashMap<LocalId, Value>,
        let_frames: &[Vec<LocalOpDef>],
        branch_modal: LtlModalCtx,
    ) -> Option<bool> {
        if let HirExpr::Bool(b) = expr {
            return Some(*b);
        }
        let spec = self.eval.spec();
        let lvl = expr_level_with_lets(
            spec,
            self.ctx,
            expr,
            let_frames,
            &mut Vec::new(),
            &mut Vec::new(),
        );
        if lvl != OpLevel::Constant {
            return None;
        }
        let mut inner_seqs = Vec::new();
        if branch_modal.allows_active_let_const() || !branch_modal.crossed_modal {
            Self::collect_direct_let_inst_seqs(expr, &mut inner_seqs);
        }
        if branch_modal.allows_active_let_const()
            && !self.active_let_inst_seqs.is_empty()
            && !matches!(
                branch_modal.kind,
                ModalKind::PendingBox { not_parity: 0, .. }
                    | ModalKind::PendingEv { not_parity: 0, .. }
            )
            && self.expr_uses_active_let_inst_op(spec, expr, let_frames)
        {
            return None;
        }
        let _guard = if branch_modal.crossed_modal && !branch_modal.allows_active_let_const() {
            Some(SolverLetSeqsGuard::set(Vec::new()))
        } else {
            (!inner_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(&inner_seqs))
        };
        if let Ok(Value::Bool(b)) = self.eval_const_env(&wrap_lets(expr.clone(), let_frames), env) {
            Some(b)
        } else {
            None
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

    fn effective_let_inst_seqs(&self, modal_ctx: LtlModalCtx) -> Vec<u32> {
        if matches!(modal_ctx.kind, ModalKind::LockedOut) {
            Vec::new()
        } else {
            self.active_let_inst_seqs.clone()
        }
    }

    fn push_state_atom(
        &mut self,
        expr: HirExpr,
        env: &HashMap<LocalId, Value>,
        pos: bool,
        modal_ctx: LtlModalCtx,
    ) -> Ltl {
        let bound: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
        let id = self.state_atoms.len();
        self.state_atoms
            .push((expr, bound, self.effective_let_inst_seqs(modal_ctx)));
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

    fn negate_ltl(&mut self, ltl: &Ltl) -> Ltl {
        match ltl {
            Ltl::True => Ltl::False,
            Ltl::False => Ltl::True,
            Ltl::StateAtom(id, pos) => Ltl::StateAtom(*id, !pos),
            Ltl::EdgeAtom(id, pos) => Ltl::EdgeAtom(*id, !pos),
            Ltl::And(a, b) => Ltl::Or(Box::new(self.negate_ltl(a)), Box::new(self.negate_ltl(b))),
            Ltl::Or(a, b) => Ltl::And(Box::new(self.negate_ltl(a)), Box::new(self.negate_ltl(b))),
            Ltl::Until(_, a, b) => {
                Ltl::Release(Box::new(self.negate_ltl(a)), Box::new(self.negate_ltl(b)))
            }
            Ltl::Release(a, b) => {
                let na = self.negate_ltl(a);
                let nb = self.negate_ltl(b);
                self.alloc_until(na, nb)
            }
        }
    }

    fn and_ltl(a: Ltl, b: Ltl) -> Ltl {
        match (&a, &b) {
            (Ltl::False, _) | (_, Ltl::False) => Ltl::False,
            (Ltl::True, _) => b,
            (_, Ltl::True) => a,
            _ => Ltl::And(Box::new(a), Box::new(b)),
        }
    }

    fn wrap_checks_with_and(guard: &Ltl, checks: Vec<(Ltl, Span)>) -> Vec<(Ltl, Span)> {
        if matches!(guard, Ltl::True) {
            return checks;
        }
        if matches!(guard, Ltl::False) {
            return Vec::new();
        }
        checks
            .into_iter()
            .map(|(c, sp)| (Self::and_ltl(guard.clone(), c), sp))
            .collect()
    }

    fn wrap_checks_eventually(&mut self, checks: Vec<(Ltl, Span)>) -> Vec<(Ltl, Span)> {
        checks
            .into_iter()
            .map(|(c, sp)| (self.make_eventually(c), sp))
            .collect()
    }

    fn lower(
        &mut self,
        expr: &HirExpr,
        negate: bool,
        env: &HashMap<LocalId, Value>,
        let_frames: &[Vec<LocalOpDef>],
        depth: usize,
    ) -> EvalResult<Ltl> {
        let (ltl, checks) =
            self.lower_inner(expr, negate, env, let_frames, depth, LtlModalCtx::ROOT)?;
        self.case_no_match_checks.extend(checks);
        Ok(ltl)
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
        modal_ctx: LtlModalCtx,
    ) -> EvalResult<(Ltl, Vec<(Ltl, Span)>)> {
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
                self.ctx,
                arg,
                caller_frames,
                &mut Vec::new(),
                &mut Vec::new(),
            ) == OpLevel::Constant
            {
                let comb_modal = modal_ctx.propagate_into_combinator();
                let _mask_let_seqs = (comb_modal.crossed_modal
                    && !comb_modal.allows_active_let_const())
                .then(|| SolverLetSeqsGuard::set(Vec::new()));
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
        self.lower_inner(
            callee_body,
            negate,
            &child_env,
            &target_frames,
            depth + 1,
            modal_ctx,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn lower_inner(
        &mut self,
        expr: &HirExpr,
        negate: bool,
        env: &HashMap<LocalId, Value>,
        let_frames: &[Vec<LocalOpDef>],
        depth: usize,
        modal_ctx: LtlModalCtx,
    ) -> EvalResult<(Ltl, Vec<(Ltl, Span)>)> {
        let spec = self.eval.spec();
        let lvl = expr_level_with_lets(
            spec,
            self.ctx,
            expr,
            let_frames,
            &mut Vec::new(),
            &mut Vec::new(),
        );

        if let HirExpr::Bool(b) = expr
            && (!modal_ctx.allows_active_let_const() || self.active_let_inst_seqs.is_empty())
        {
            return Ok((if *b ^ negate { Ltl::True } else { Ltl::False }, Vec::new()));
        }

        let has_active_or_inner_let_seqs =
            !self.active_let_inst_seqs.is_empty() || matches!(expr, HirExpr::Let { .. });

        if lvl == OpLevel::Constant
            && !(modal_ctx.allows_active_let_const() && has_active_or_inner_let_seqs)
        {
            let _mask_let_seqs = modal_ctx
                .crossed_modal
                .then(|| SolverLetSeqsGuard::set(Vec::new()));
            if let Ok(Value::Bool(b)) =
                self.eval_const_env(&wrap_lets(expr.clone(), let_frames), env)
            {
                return Ok((if b ^ negate { Ltl::True } else { Ltl::False }, Vec::new()));
            }
        }

        if lvl <= OpLevel::State
            && !(matches!(expr, HirExpr::Let { .. })
                && ((lvl == OpLevel::State && !matches!(modal_ctx.kind, ModalKind::LockedOut))
                    || modal_ctx.allows_active_let_const()))
        {
            return Ok((
                self.push_state_atom(wrap_lets(expr.clone(), let_frames), env, !negate, modal_ctx),
                Vec::new(),
            ));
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
        if lvl == OpLevel::Action
            && !matches!(expr, HirExpr::Let { .. } | HirExpr::EnabledScope { .. })
        {
            if !modal_ctx.is_direct_boxev_or_evbox() {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message:
                            "Temporal formulas containing actions must be of forms <>[]A or []<>A."
                                .to_owned(),
                    },
                    expr.span().unwrap_or_default(),
                ));
            }
            let bound: Vec<(LocalId, Value)> = env.iter().map(|(k, v)| (*k, v.clone())).collect();
            return Ok((
                self.push_edge_atom(
                    EdgePred::Action {
                        action: wrap_lets(expr.clone(), let_frames),
                        bound,
                        let_inst_seqs: self.effective_let_inst_seqs(modal_ctx),
                    },
                    !negate,
                ),
                Vec::new(),
            ));
        }

        match expr {
            HirExpr::Not(inner, _) => self.lower_inner(
                inner,
                !negate,
                env,
                let_frames,
                depth,
                modal_ctx.after_not(),
            ),
            HirExpr::And(items, _) => {
                let branch_modal = modal_ctx.propagate_into_combinator();
                let mut surviving = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(b) =
                        self.try_eval_pure_const_bool(item, env, let_frames, branch_modal)
                    {
                        if !b {
                            return Ok((if negate { Ltl::True } else { Ltl::False }, Vec::new()));
                        }
                        continue;
                    }
                    surviving.push(item);
                }
                if surviving.is_empty() {
                    return Ok((if negate { Ltl::False } else { Ltl::True }, Vec::new()));
                }
                if surviving.len() == 1 {
                    return self.lower_inner(
                        surviving[0],
                        negate,
                        env,
                        let_frames,
                        depth,
                        modal_ctx,
                    );
                }
                let child_modal = modal_ctx.propagate_into_combinator();
                let (mut acc, mut out_checks) =
                    self.lower_inner(surviving[0], negate, env, let_frames, depth, child_modal)?;
                let mut prev_ltls = Vec::with_capacity(surviving.len());
                prev_ltls.push(acc.clone());
                for item in &surviving[1..] {
                    let (rhs, rhs_checks) =
                        self.lower_inner(item, negate, env, let_frames, depth, child_modal)?;
                    if !rhs_checks.is_empty() {
                        let mut guard = Ltl::True;
                        for prev in &prev_ltls {
                            let pos = if negate {
                                self.negate_ltl(prev)
                            } else {
                                prev.clone()
                            };
                            guard = Self::and_ltl(guard, pos);
                        }
                        out_checks.extend(Self::wrap_checks_with_and(&guard, rhs_checks));
                    }
                    prev_ltls.push(rhs.clone());
                    acc = if negate {
                        Ltl::Or(Box::new(acc), Box::new(rhs))
                    } else {
                        Ltl::And(Box::new(acc), Box::new(rhs))
                    };
                }
                Ok((acc, out_checks))
            }
            HirExpr::Or(items, _) => {
                let branch_modal = modal_ctx.propagate_into_combinator();
                let mut surviving = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(b) =
                        self.try_eval_pure_const_bool(item, env, let_frames, branch_modal)
                    {
                        if b {
                            return Ok((if negate { Ltl::False } else { Ltl::True }, Vec::new()));
                        }
                        continue;
                    }
                    surviving.push(item);
                }
                if surviving.is_empty() {
                    return Ok((if negate { Ltl::True } else { Ltl::False }, Vec::new()));
                }
                if surviving.len() == 1 {
                    return self.lower_inner(
                        surviving[0],
                        negate,
                        env,
                        let_frames,
                        depth,
                        modal_ctx,
                    );
                }
                let child_modal = modal_ctx.propagate_into_combinator();
                let (mut acc, mut out_checks) =
                    self.lower_inner(surviving[0], negate, env, let_frames, depth, child_modal)?;
                let mut prev_ltls = Vec::with_capacity(surviving.len());
                prev_ltls.push(acc.clone());
                for item in &surviving[1..] {
                    let (rhs, rhs_checks) =
                        self.lower_inner(item, negate, env, let_frames, depth, child_modal)?;
                    if !rhs_checks.is_empty() {
                        let mut guard = Ltl::True;
                        for prev in &prev_ltls {
                            let neg = if negate {
                                prev.clone()
                            } else {
                                self.negate_ltl(prev)
                            };
                            guard = Self::and_ltl(guard, neg);
                        }
                        out_checks.extend(Self::wrap_checks_with_and(&guard, rhs_checks));
                    }
                    prev_ltls.push(rhs.clone());
                    acc = if negate {
                        Ltl::And(Box::new(acc), Box::new(rhs))
                    } else {
                        Ltl::Or(Box::new(acc), Box::new(rhs))
                    };
                }
                Ok((acc, out_checks))
            }
            HirExpr::Implies(a, b, _) => {
                let lhs_modal = modal_ctx.into_implies_lhs();
                let rhs_modal = modal_ctx.propagate_into_combinator();
                if let Some(lhs_b) = self.try_eval_pure_const_bool(a, env, let_frames, lhs_modal) {
                    return if lhs_b {
                        self.lower_inner(b, negate, env, let_frames, depth, modal_ctx)
                    } else {
                        Ok((if negate { Ltl::False } else { Ltl::True }, Vec::new()))
                    };
                }
                if let Some(rhs_b) = self.try_eval_pure_const_bool(b, env, let_frames, rhs_modal)
                    && rhs_b
                {
                    return Ok((if negate { Ltl::False } else { Ltl::True }, Vec::new()));
                }
                let (lhs, mut out_checks) =
                    self.lower_inner(a, !negate, env, let_frames, depth, lhs_modal)?;
                let (rhs, rhs_checks) =
                    self.lower_inner(b, negate, env, let_frames, depth, rhs_modal)?;
                if !rhs_checks.is_empty() {
                    let a_pos = if negate {
                        lhs.clone()
                    } else {
                        self.negate_ltl(&lhs)
                    };
                    out_checks.extend(Self::wrap_checks_with_and(&a_pos, rhs_checks));
                }
                let ltl = if negate {
                    Ltl::And(Box::new(lhs), Box::new(rhs))
                } else {
                    Ltl::Or(Box::new(lhs), Box::new(rhs))
                };
                Ok((ltl, out_checks))
            }
            HirExpr::Iff(a, b, _) => {
                let child_modal = LtlModalCtx {
                    kind: ModalKind::LockedOut,
                    crossed_modal: modal_ctx.crossed_modal,
                };
                let (a_pos, mut out_checks) =
                    self.lower_inner(a, false, env, let_frames, depth, child_modal)?;
                let (a_neg, _) = self.lower_inner(a, true, env, let_frames, depth, child_modal)?;
                let (b_pos, b_checks) =
                    self.lower_inner(b, false, env, let_frames, depth, child_modal)?;
                let (b_neg, _) = self.lower_inner(b, true, env, let_frames, depth, child_modal)?;
                out_checks.extend(b_checks);
                let ltl = if negate {
                    Ltl::Or(
                        Box::new(Ltl::And(Box::new(a_pos), Box::new(b_neg))),
                        Box::new(Ltl::And(Box::new(a_neg), Box::new(b_pos))),
                    )
                } else {
                    Ltl::Or(
                        Box::new(Ltl::And(Box::new(a_pos), Box::new(b_pos))),
                        Box::new(Ltl::And(Box::new(a_neg), Box::new(b_neg))),
                    )
                };
                Ok((ltl, out_checks))
            }
            HirExpr::Always(inner, _) => {
                let (sub, sub_checks) = self.lower_inner(
                    inner,
                    negate,
                    env,
                    let_frames,
                    depth,
                    modal_ctx.after_always(),
                )?;
                let checks = self.wrap_checks_eventually(sub_checks);
                let ltl = if negate {
                    self.make_eventually(sub)
                } else {
                    Self::make_always(sub)
                };
                Ok((ltl, checks))
            }
            HirExpr::Eventually(inner, _) => {
                let (sub, sub_checks) = self.lower_inner(
                    inner,
                    negate,
                    env,
                    let_frames,
                    depth,
                    modal_ctx.after_eventually(),
                )?;
                let checks = self.wrap_checks_eventually(sub_checks);
                let ltl = if negate {
                    Self::make_always(sub)
                } else {
                    self.make_eventually(sub)
                };
                Ok((ltl, checks))
            }
            HirExpr::LeadsTo(a, b, _) => {
                let child_modal = LtlModalCtx::enter_temporal_op();
                if negate {
                    // ~( [](a => <>b) ) = <>(a /\ []~b)
                    let (a_pos, a_checks) =
                        self.lower_inner(a, false, env, let_frames, depth, child_modal)?;
                    let (b_neg, b_checks) =
                        self.lower_inner(b, true, env, let_frames, depth, child_modal)?;
                    let mut checks = self.wrap_checks_eventually(a_checks);
                    for (chk, sp) in b_checks {
                        let ev_chk = self.make_eventually(chk);
                        let guarded = Self::and_ltl(a_pos.clone(), ev_chk);
                        checks.push((self.make_eventually(guarded), sp));
                    }
                    let always_not_b = Self::make_always(b_neg);
                    let ltl = self
                        .alloc_until(Ltl::True, Ltl::And(Box::new(a_pos), Box::new(always_not_b)));
                    Ok((ltl, checks))
                } else {
                    // [](~a \/ <>b)
                    let (a_neg, a_checks) =
                        self.lower_inner(a, true, env, let_frames, depth, child_modal)?;
                    let (b_pos, b_checks) =
                        self.lower_inner(b, false, env, let_frames, depth, child_modal)?;
                    let mut checks = self.wrap_checks_eventually(a_checks);
                    if !b_checks.is_empty() {
                        let (a_pos, _) =
                            self.lower_inner(a, false, env, let_frames, depth, child_modal)?;
                        for (chk, sp) in b_checks {
                            let ev_chk = self.make_eventually(chk);
                            let guarded = Self::and_ltl(a_pos.clone(), ev_chk);
                            checks.push((self.make_eventually(guarded), sp));
                        }
                    }
                    let ev_b = self.make_eventually(b_pos);
                    let ltl = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(Ltl::Or(Box::new(a_neg), Box::new(ev_b))),
                    );
                    Ok((ltl, checks))
                }
            }
            HirExpr::BoxAction { action, vars, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let let_inst_seqs = self.effective_let_inst_seqs(modal_ctx);
                let edge_atom = self.push_edge_atom(
                    EdgePred::BoxAction {
                        action: wrap_lets(*action.clone(), let_frames),
                        vars: wrap_lets(*vars.clone(), let_frames),
                        bound,
                        let_inst_seqs,
                    },
                    !negate,
                );
                let ltl = if negate {
                    self.alloc_until(Ltl::True, edge_atom)
                } else {
                    Ltl::Release(Box::new(Ltl::False), Box::new(edge_atom))
                };
                Ok((ltl, Vec::new()))
            }
            HirExpr::AngleAction { action, vars, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let let_inst_seqs = self.effective_let_inst_seqs(modal_ctx);
                let edge_atom = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrap_lets(*action.clone(), let_frames),
                        vars: wrap_lets(*vars.clone(), let_frames),
                        bound,
                        let_inst_seqs,
                        wf_enabled_atom: None,
                    },
                    !negate,
                );
                let ltl = if negate {
                    Ltl::Release(Box::new(Ltl::False), Box::new(edge_atom))
                } else {
                    self.alloc_until(Ltl::True, edge_atom)
                };
                Ok((ltl, Vec::new()))
            }
            HirExpr::EnabledScope {
                scope_id,
                body,
                num_vars,
                ..
            } => {
                let prev = self.active_enabled_scope;
                self.active_enabled_scope = Some((*scope_id, *num_vars));
                let res = self.lower_inner(body, negate, env, let_frames, depth, modal_ctx);
                self.active_enabled_scope = prev;
                res
            }
            HirExpr::WeakFairness { vars, action, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let wrapped_act = wrap_lets(*action.clone(), let_frames);
                let wrapped_vars = wrap_lets(*vars.clone(), let_frames);
                let angle = make_angle_action(&wrapped_act, &wrapped_vars);
                let sp = action.span().unwrap_or_default();
                let scoped_angle = if let Some((scope_id, num_vars)) = self.active_enabled_scope {
                    HirExpr::EnabledScope {
                        scope_id,
                        body: Box::new(angle),
                        num_vars,
                        span: sp,
                    }
                } else {
                    angle
                };
                let enabled_expr = HirExpr::Enabled(Box::new(scoped_angle), sp);
                let en_pos = self.push_state_atom(enabled_expr.clone(), env, true, modal_ctx);
                let Ltl::StateAtom(en_id, _) = en_pos else {
                    unreachable!("push_state_atom always returns StateAtom");
                };
                let en_neg = self.push_state_atom(enabled_expr, env, false, modal_ctx);
                let eff_seqs = self.effective_let_inst_seqs(modal_ctx);
                let act_pos = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act.clone(),
                        vars: wrapped_vars.clone(),
                        bound: bound.clone(),
                        let_inst_seqs: eff_seqs.clone(),
                        wf_enabled_atom: Some(en_id),
                    },
                    true,
                );
                let act_neg = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act,
                        vars: wrapped_vars,
                        bound,
                        let_inst_seqs: eff_seqs,
                        wf_enabled_atom: Some(en_id),
                    },
                    false,
                );
                let ltl = if negate {
                    // <>[] en /\ <>[] ~act
                    let fg_en = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(en_pos)),
                    );
                    let fg_not_act = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(act_neg)),
                    );
                    Ltl::And(Box::new(fg_en), Box::new(fg_not_act))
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
                    Ltl::Or(Box::new(gf_not_en), Box::new(gf_act))
                };
                Ok((ltl, Vec::new()))
            }
            HirExpr::StrongFairness { vars, action, .. } => {
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                let wrapped_act = wrap_lets(*action.clone(), let_frames);
                let wrapped_vars = wrap_lets(*vars.clone(), let_frames);
                let angle = make_angle_action(&wrapped_act, &wrapped_vars);
                let sp = action.span().unwrap_or_default();
                let scoped_angle = if let Some((scope_id, num_vars)) = self.active_enabled_scope {
                    HirExpr::EnabledScope {
                        scope_id,
                        body: Box::new(angle),
                        num_vars,
                        span: sp,
                    }
                } else {
                    angle
                };
                let enabled_expr = HirExpr::Enabled(Box::new(scoped_angle), sp);
                let en_pos = self.push_state_atom(enabled_expr.clone(), env, true, modal_ctx);
                let en_neg = self.push_state_atom(enabled_expr, env, false, modal_ctx);
                let eff_seqs = self.effective_let_inst_seqs(modal_ctx);
                let act_pos = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act.clone(),
                        vars: wrapped_vars.clone(),
                        bound: bound.clone(),
                        let_inst_seqs: eff_seqs.clone(),
                        wf_enabled_atom: None,
                    },
                    true,
                );
                let act_neg = self.push_edge_atom(
                    EdgePred::AngleAction {
                        action: wrapped_act,
                        vars: wrapped_vars,
                        bound,
                        let_inst_seqs: eff_seqs,
                        wf_enabled_atom: None,
                    },
                    false,
                );
                let ltl = if negate {
                    // []<> en /\ <>[] ~act
                    let gf_en = Ltl::Release(
                        Box::new(Ltl::False),
                        Box::new(self.alloc_until(Ltl::True, en_pos)),
                    );
                    let fg_not_act = self.alloc_until(
                        Ltl::True,
                        Ltl::Release(Box::new(Ltl::False), Box::new(act_neg)),
                    );
                    Ltl::And(Box::new(gf_en), Box::new(fg_not_act))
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
                    Ltl::Or(Box::new(fg_not_en), Box::new(gf_act))
                };
                Ok((ltl, Vec::new()))
            }
            HirExpr::OpCall { op, args, span } => {
                let resolved = self.ctx.resolve_op(*op);
                let skip = self.ctx.override_skip_args(*op);
                let eff_args = if skip > 0 {
                    if args.len() < skip {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: format!(
                                    "Operator `{}` expected at least {skip} arguments, got {}",
                                    spec.op(*op).name,
                                    args.len()
                                ),
                            },
                            *span,
                        ));
                    }
                    &args[skip..]
                } else {
                    args
                };
                if self.ctx.resolve_op_builtin(resolved).is_some()
                    || self.ctx.const_op_override(resolved).is_some()
                {
                    return Ok((
                        self.push_state_atom(
                            wrap_lets(expr.clone(), let_frames),
                            env,
                            !negate,
                            modal_ctx,
                        ),
                        Vec::new(),
                    ));
                }
                let target = if resolved == *op
                    && spec.op(resolved).is_inst_wrapper
                    && self.ctx.bypass_wrapper_override(*op)
                {
                    unwrap_inst_wrapper_target(spec, resolved)
                } else {
                    resolved
                };
                let op_def = spec.op(target);
                let OpBody::Expr(inner) = &op_def.body else {
                    return Ok((
                        self.push_state_atom(
                            wrap_lets(expr.clone(), let_frames),
                            env,
                            !negate,
                            modal_ctx,
                        ),
                        Vec::new(),
                    ));
                };
                self.bind_call_args_and_lower(
                    &op_def.params,
                    eff_args,
                    inner,
                    env,
                    let_frames,
                    &[],
                    negate,
                    depth,
                    *span,
                    modal_ctx,
                )
                .map_err(|e| e.with_frame(op_def.name.clone(), *span))
            }
            HirExpr::LocalVar { local, .. } => {
                let Some((idx, def)) = find_let_def(let_frames, *local) else {
                    return Ok((
                        self.push_state_atom(
                            wrap_lets(expr.clone(), let_frames),
                            env,
                            !negate,
                            modal_ctx,
                        ),
                        Vec::new(),
                    ));
                };
                let body = def.body.clone();
                self.lower_inner(
                    &body,
                    negate,
                    env,
                    &let_frames[..=idx],
                    depth + 1,
                    modal_ctx,
                )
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
                    modal_ctx,
                )
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => self.expand_temporal_quant(
                binders, 0, body, env, let_frames, depth, negate, true, *span, modal_ctx,
            ),
            HirExpr::Exists {
                binders,
                body,
                span,
            } => self.expand_temporal_quant(
                binders, 0, body, env, let_frames, depth, negate, false, *span, modal_ctx,
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let child_modal = modal_ctx.propagate_into_combinator();
                if let Some(b) = self.try_eval_pure_const_bool(cond, env, let_frames, child_modal) {
                    return if b {
                        self.lower_inner(then_br, negate, env, let_frames, depth, modal_ctx)
                    } else {
                        self.lower_inner(else_br, negate, env, let_frames, depth, modal_ctx)
                    };
                }
                let cond_lvl = expr_level_with_lets(
                    spec,
                    self.ctx,
                    cond,
                    let_frames,
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
                if cond_lvl == OpLevel::Constant {
                    let wrapped_cond = wrap_lets(*cond.clone(), let_frames);
                    let _mask_let_seqs = (child_modal.crossed_modal
                        && !child_modal.allows_active_let_const())
                    .then(|| SolverLetSeqsGuard::set(Vec::new()));
                    let Value::Bool(b) = self.eval_const_env(&wrapped_cond, env)? else {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "IF condition must evaluate to BOOLEAN".to_owned(),
                            },
                            cond.span().unwrap_or_default(),
                        ));
                    };
                    return if b {
                        self.lower_inner(then_br, negate, env, let_frames, depth, child_modal)
                    } else {
                        self.lower_inner(else_br, negate, env, let_frames, depth, child_modal)
                    };
                }
                let (c_pos, c_neg, mut out_checks) = if cond_lvl <= OpLevel::State {
                    let wrapped_cond = wrap_lets(*cond.clone(), let_frames);
                    (
                        self.push_state_atom(wrapped_cond.clone(), env, true, child_modal),
                        self.push_state_atom(wrapped_cond, env, false, child_modal),
                        Vec::new(),
                    )
                } else {
                    let (p, chks) =
                        self.lower_inner(cond, false, env, let_frames, depth, child_modal)?;
                    let (n, _) =
                        self.lower_inner(cond, true, env, let_frames, depth, child_modal)?;
                    (p, n, chks)
                };
                let (t, t_checks) =
                    self.lower_inner(then_br, negate, env, let_frames, depth, child_modal)?;
                let (e, e_checks) =
                    self.lower_inner(else_br, negate, env, let_frames, depth, child_modal)?;
                out_checks.extend(Self::wrap_checks_with_and(&c_pos, t_checks));
                out_checks.extend(Self::wrap_checks_with_and(&c_neg, e_checks));
                Ok((
                    Ltl::Or(
                        Box::new(Ltl::And(Box::new(c_pos), Box::new(t))),
                        Box::new(Ltl::And(Box::new(c_neg), Box::new(e))),
                    ),
                    out_checks,
                ))
            }
            HirExpr::Case { arms, other, span } => {
                let child_modal = modal_ctx.propagate_into_combinator();
                if arms.is_empty() {
                    return match other {
                        Some(o) => self.lower_inner(o, negate, env, let_frames, depth, child_modal),
                        None => Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "CASE expression with no matching arm".to_owned(),
                            },
                            *span,
                        )),
                    };
                }
                let mut guard_pairs = Vec::with_capacity(arms.len());
                let mut out_checks = Vec::new();
                let mut prefix_neg = Ltl::True;
                let mut arm_ltls = Vec::with_capacity(arms.len());
                for (cond, arm_body) in arms {
                    let cond_lvl = expr_level_with_lets(
                        spec,
                        self.ctx,
                        cond,
                        let_frames,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    );
                    let (c_pos, c_neg) = if cond_lvl <= OpLevel::State {
                        let wrapped_cond = wrap_lets(cond.clone(), let_frames);
                        (
                            self.push_state_atom(wrapped_cond.clone(), env, true, child_modal),
                            self.push_state_atom(wrapped_cond, env, false, child_modal),
                        )
                    } else {
                        let (p, c_checks) =
                            self.lower_inner(cond, false, env, let_frames, depth, child_modal)?;
                        out_checks.extend(Self::wrap_checks_with_and(&prefix_neg, c_checks));
                        let (n, _) =
                            self.lower_inner(cond, true, env, let_frames, depth, child_modal)?;
                        (p, n)
                    };
                    let (b_ltl, b_checks) =
                        self.lower_inner(arm_body, negate, env, let_frames, depth, child_modal)?;
                    if !b_checks.is_empty() {
                        let arm_guard = Self::and_ltl(prefix_neg.clone(), c_pos.clone());
                        out_checks.extend(Self::wrap_checks_with_and(&arm_guard, b_checks));
                    }
                    prefix_neg = Self::and_ltl(prefix_neg, c_neg.clone());
                    guard_pairs.push((c_pos, c_neg));
                    arm_ltls.push(b_ltl);
                }
                let mut acc = if let Some(o) = other {
                    let (o_ltl, o_checks) =
                        self.lower_inner(o, negate, env, let_frames, depth, child_modal)?;
                    out_checks.extend(Self::wrap_checks_with_and(&prefix_neg, o_checks));
                    o_ltl
                } else {
                    if !matches!(prefix_neg, Ltl::False) {
                        out_checks.push((prefix_neg, *span));
                    }
                    Ltl::True
                };
                for ((c_pos, c_neg), b_ltl) in guard_pairs.into_iter().zip(arm_ltls).rev() {
                    acc = Ltl::Or(
                        Box::new(Ltl::And(Box::new(c_pos), Box::new(b_ltl))),
                        Box::new(Ltl::And(Box::new(c_neg), Box::new(acc))),
                    );
                }
                Ok((acc, out_checks))
            }
            HirExpr::WhilePlus(a, b, _) => {
                let child_modal = LtlModalCtx::enter_temporal_op();
                if negate {
                    let (a_pos, a_checks) =
                        self.lower_inner(a, false, env, let_frames, depth, child_modal)?;
                    let (b_neg, b_checks) =
                        self.lower_inner(b, true, env, let_frames, depth, child_modal)?;
                    let mut checks = self.wrap_checks_eventually(a_checks);
                    checks.extend(self.wrap_checks_eventually(b_checks));
                    Ok((self.alloc_until(a_pos, b_neg), checks))
                } else {
                    let (a_neg, a_checks) =
                        self.lower_inner(a, true, env, let_frames, depth, child_modal)?;
                    let (b_pos, b_checks) =
                        self.lower_inner(b, false, env, let_frames, depth, child_modal)?;
                    let mut checks = self.wrap_checks_eventually(a_checks);
                    checks.extend(self.wrap_checks_eventually(b_checks));
                    Ok((Ltl::Release(Box::new(a_neg), Box::new(b_pos)), checks))
                }
            }
            HirExpr::TempForall { vars, body, span } | HirExpr::TempExists { vars, body, span } => {
                let child_modal = modal_ctx.propagate_into_combinator();
                let is_exists = matches!(expr, HirExpr::TempExists { .. });
                let used_vars: Vec<LocalId> = vars
                    .iter()
                    .copied()
                    .filter(|v| body.uses_local(*v))
                    .collect();
                if used_vars.is_empty() {
                    return self.lower_inner(body, negate, env, let_frames, depth, child_modal);
                }
                let witness_defs = if is_exists {
                    extract_temp_exists_witnesses(spec, self.ctx, &used_vars, body, let_frames)
                } else {
                    extract_temp_forall_witnesses(spec, self.ctx, &used_vars, body, let_frames)
                };
                if let Some(witnesses) = witness_defs {
                    let mut child_frames = let_frames.to_vec();
                    let defs: Vec<LocalOpDef> = witnesses
                        .into_iter()
                        .map(|(local, w)| LocalOpDef {
                            local,
                            name: format!("_ee_{}", local.0),
                            params: Vec::new(),
                            body: w,
                            span: *span,
                        })
                        .collect();
                    child_frames.push(defs);
                    return self.lower_inner(body, negate, env, &child_frames, depth, child_modal);
                }
                Err(EvalError::new(
                    EvalErrorKind::UnsupportedTemporal {
                        message:
                            "Unbounded temporal quantifier (\\AA/\\EE) cannot be model-checked directly"
                                .to_owned(),
                    },
                    *span,
                ))
            }
            HirExpr::Let {
                defs,
                body,
                inst_seqs,
                ..
            } => {
                let mut child_frames = let_frames.to_vec();
                child_frames.push(defs.clone());
                let is_locked_out = matches!(modal_ctx.kind, ModalKind::LockedOut);
                let saved_seqs_len = self.active_let_inst_seqs.len();
                if !is_locked_out {
                    self.active_let_inst_seqs.extend_from_slice(inst_seqs);
                }
                let _let_guard = (!is_locked_out && !inst_seqs.is_empty())
                    .then(|| SolverLetSeqsGuard::push(inst_seqs));
                let res = self.lower_inner(body, negate, env, &child_frames, depth, modal_ctx);
                self.active_let_inst_seqs.truncate(saved_seqs_len);
                res
            }
            _ if lvl == OpLevel::Action => {
                if !modal_ctx.is_direct_boxev_or_evbox() {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message:
                                "Temporal formulas containing actions must be of forms <>[]A or []<>A."
                                    .to_owned(),
                        },
                        expr.span().unwrap_or_default(),
                    ));
                }
                let bound: Vec<(LocalId, Value)> =
                    env.iter().map(|(k, v)| (*k, v.clone())).collect();
                Ok((
                    self.push_edge_atom(
                        EdgePred::Action {
                            action: wrap_lets(expr.clone(), let_frames),
                            bound,
                            let_inst_seqs: self.effective_let_inst_seqs(modal_ctx),
                        },
                        !negate,
                    ),
                    Vec::new(),
                ))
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
        modal_ctx: LtlModalCtx,
    ) -> EvalResult<(Ltl, Vec<(Ltl, Span)>)> {
        if idx == binders.len() {
            return self.lower_inner(body, negate, env, let_frames, depth, modal_ctx);
        }
        let set_val = {
            let comb_modal = modal_ctx.propagate_into_combinator();
            let _mask_let_seqs = (comb_modal.crossed_modal
                && !comb_modal.allows_active_let_const())
            .then(|| SolverLetSeqsGuard::set(Vec::new()));
            self.eval_const_env(&wrap_lets(*binders[idx].set.clone(), let_frames), env)?
        };
        let elems = set_val.enumerate_at(binders[idx].span)?;
        let effective_and = is_forall ^ negate;
        if elems.is_empty() {
            return Ok((
                if effective_and { Ltl::True } else { Ltl::False },
                Vec::new(),
            ));
        }
        let next_modal = if elems.len() > 1 {
            modal_ctx.propagate_into_combinator()
        } else {
            modal_ctx
        };
        let mut results = Vec::with_capacity(elems.len());
        let mut all_checks = Vec::new();
        for elem in elems {
            let mut child_env = env.clone();
            bind_liveness_pattern(
                &binders[idx].pattern,
                &elem,
                &mut child_env,
                span,
                "temporal quantifier",
            )?;
            let (item_ltl, item_checks) = self.expand_temporal_quant(
                binders,
                idx + 1,
                body,
                &child_env,
                let_frames,
                depth,
                negate,
                is_forall,
                span,
                next_modal,
            )?;
            results.push(item_ltl);
            all_checks.extend(item_checks);
        }
        let mut acc = results.remove(0);
        for item in results {
            acc = if effective_and {
                Ltl::And(Box::new(acc), Box::new(item))
            } else {
                Ltl::Or(Box::new(acc), Box::new(item))
            };
        }
        Ok((acc, all_checks))
    }
}

fn collect_conjuncts<'a>(expr: &'a HirExpr, out: &mut Vec<&'a HirExpr>) {
    match expr {
        HirExpr::And(items, _) => {
            for item in items {
                collect_conjuncts(item, out);
            }
        }
        other => out.push(other),
    }
}

fn match_var_eq_witness(v: LocalId, used_vars: &[LocalId], expr: &HirExpr) -> Option<HirExpr> {
    if let HirExpr::BinOp {
        op: BinOp::Eq,
        lhs,
        rhs,
        ..
    } = expr
    {
        if matches!(lhs.as_ref(), HirExpr::LocalVar { local, .. } if *local == v)
            && !used_vars.iter().any(|u| rhs.uses_local(*u))
        {
            return Some(rhs.as_ref().clone());
        }
        if matches!(rhs.as_ref(), HirExpr::LocalVar { local, .. } if *local == v)
            && !used_vars.iter().any(|u| lhs.uses_local(*u))
        {
            return Some(lhs.as_ref().clone());
        }
    }
    None
}

#[allow(clippy::too_many_lines)]
fn expr_uses_local_in_temporal_or_primed(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    target: LocalId,
    let_frames: &[Vec<LocalOpDef>],
) -> bool {
    fn walk(
        spec: &CompiledSpec,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        target: LocalId,
        let_frames: &[Vec<LocalOpDef>],
        in_temporal_or_primed: bool,
    ) -> bool {
        if !expr.uses_local(target) {
            return false;
        }
        if in_temporal_or_primed {
            return true;
        }
        match expr {
            HirExpr::Always(..)
            | HirExpr::Eventually(..)
            | HirExpr::LeadsTo(..)
            | HirExpr::WhilePlus(..)
            | HirExpr::BoxAction { .. }
            | HirExpr::AngleAction { .. }
            | HirExpr::WeakFairness { .. }
            | HirExpr::StrongFairness { .. }
            | HirExpr::TempForall { .. }
            | HirExpr::TempExists { .. }
            | HirExpr::Prime(..)
            | HirExpr::Unchanged(..)
            | HirExpr::ActionCompose(..)
            | HirExpr::Enabled(..)
            | HirExpr::EnabledScope { .. }
            | HirExpr::EnabledVar { .. }
            | HirExpr::Builtin {
                op: BuiltinOp::RTBound | BuiltinOp::RTnow,
                ..
            } => true,
            HirExpr::OpCall { args, .. } => {
                if args.iter().any(|a| a.uses_local(target))
                    && expr_level_with_lets(
                        spec,
                        ctx,
                        expr,
                        let_frames,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    ) > OpLevel::State
                {
                    return true;
                }
                args.iter()
                    .any(|a| walk(spec, ctx, a, target, let_frames, false))
            }
            HirExpr::LocalCall { local, args, .. } => {
                if (*local == target || args.iter().any(|a| a.uses_local(target)))
                    && expr_level_with_lets(
                        spec,
                        ctx,
                        expr,
                        let_frames,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    ) > OpLevel::State
                {
                    return true;
                }
                args.iter()
                    .any(|a| walk(spec, ctx, a, target, let_frames, false))
            }
            HirExpr::Let { defs, body, .. } => {
                let mut child_frames = let_frames.to_vec();
                child_frames.push(defs.clone());
                let mut tainted = vec![target];
                for d in defs {
                    let shadow_in_params = |t: LocalId| d.params.iter().any(|p| p.local == t);
                    if tainted
                        .iter()
                        .copied()
                        .filter(|&t| !shadow_in_params(t))
                        .any(|t| walk(spec, ctx, &d.body, t, &child_frames, false))
                    {
                        return true;
                    }
                    if tainted
                        .iter()
                        .copied()
                        .filter(|&t| !shadow_in_params(t))
                        .any(|t| d.body.uses_local(t))
                        && !tainted.contains(&d.local)
                    {
                        tainted.push(d.local);
                    }
                    if d.local == target {
                        tainted.retain(|&t| t != target);
                    }
                }
                tainted
                    .iter()
                    .any(|&t| walk(spec, ctx, body, t, &child_frames, false))
            }
            _ => {
                let mut found = false;
                expr.visit_children(&mut |child| {
                    if !found && walk(spec, ctx, child, target, let_frames, false) {
                        found = true;
                    }
                });
                found
            }
        }
    }
    walk(spec, ctx, expr, target, let_frames, false)
}

fn extract_temp_exists_witnesses(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    used_vars: &[LocalId],
    body: &HirExpr,
    let_frames: &[Vec<LocalOpDef>],
) -> Option<Vec<(LocalId, HirExpr)>> {
    let mut conjuncts = Vec::new();
    collect_conjuncts(body, &mut conjuncts);
    let mut witnesses = Vec::with_capacity(used_vars.len());
    for &v in used_vars {
        let mut found: Option<HirExpr> = None;
        for c in &conjuncts {
            if let HirExpr::Always(inner, _) = c
                && let Some(w) = match_var_eq_witness(v, used_vars, inner)
                && expr_level_with_lets(spec, ctx, &w, let_frames, &mut Vec::new(), &mut Vec::new())
                    <= OpLevel::State
            {
                found = Some(w);
                break;
            }
        }
        if found.is_none() && !expr_uses_local_in_temporal_or_primed(spec, ctx, body, v, let_frames)
        {
            for c in &conjuncts {
                if let Some(w) = match_var_eq_witness(v, used_vars, c)
                    && expr_level_with_lets(
                        spec,
                        ctx,
                        &w,
                        let_frames,
                        &mut Vec::new(),
                        &mut Vec::new(),
                    ) <= OpLevel::State
                {
                    found = Some(w);
                    break;
                }
            }
        }
        witnesses.push((v, found?));
    }
    Some(witnesses)
}

fn extract_temp_forall_witnesses(
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    used_vars: &[LocalId],
    body: &HirExpr,
    let_frames: &[Vec<LocalOpDef>],
) -> Option<Vec<(LocalId, HirExpr)>> {
    let HirExpr::Implies(ante, _, _) = body else {
        return None;
    };
    let mut conjuncts = Vec::new();
    collect_conjuncts(ante, &mut conjuncts);
    let mut witnesses = Vec::with_capacity(used_vars.len());
    for &v in used_vars {
        let mut found: Option<HirExpr> = None;
        for c in &conjuncts {
            if let HirExpr::Always(inner, _) = c
                && let Some(w) = match_var_eq_witness(v, used_vars, inner)
                && expr_level_with_lets(spec, ctx, &w, let_frames, &mut Vec::new(), &mut Vec::new())
                    <= OpLevel::State
            {
                found = Some(w);
                break;
            }
        }
        witnesses.push((v, found?));
    }
    Some(witnesses)
}

fn evaluate_state_atoms(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    atoms: &[StateAtomEntry],
) -> EvalResult<Vec<Vec<bool>>> {
    let mut results = vec![vec![false; atoms.len()]; graph.states.len()];
    let hir = HirEvaluator::new(Arc::new(eval.spec().clone()));
    for (u, state) in graph.states.iter().enumerate() {
        for (a_idx, (expr, bound, let_inst_seqs)) in atoms.iter().enumerate() {
            let _let_guard =
                (!let_inst_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(let_inst_seqs));
            let val = if bound.is_empty() {
                eval.eval_hir(ctx, expr, &state.0, None, false)
                    .map_err(EvalError::with_liveness_runtime_err)?
            } else {
                hir.eval_hir_with_locals(ctx, expr, &state.0, None, false, bound)
                    .map_err(EvalError::with_liveness_runtime_err)?
            };
            let Value::Bool(b) = val else {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "State predicate inside temporal property must return BOOLEAN"
                            .to_owned(),
                    },
                    expr.span().unwrap_or_default(),
                )
                .with_liveness_runtime_err());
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
            .map_err(EvalError::with_liveness_runtime_err)
    } else {
        hir.eval_action_bool_with_locals(ctx, action, state_u, state_v, bound)
            .map_err(EvalError::with_liveness_runtime_err)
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
            eval.eval_hir(ctx, vars, &state_u.0, Some(&next_partial), false)
                .map_err(EvalError::with_liveness_runtime_err)?,
            eval.eval_hir(ctx, vars, &state_u.0, Some(&next_partial), true)
                .map_err(EvalError::with_liveness_runtime_err)?,
        )
    } else {
        (
            hir.eval_hir_with_locals(ctx, vars, &state_u.0, Some(&next_partial), false, bound)
                .map_err(EvalError::with_liveness_runtime_err)?,
            hir.eval_hir_with_locals(ctx, vars, &state_u.0, Some(&next_partial), true, bound)
                .map_err(EvalError::with_liveness_runtime_err)?,
        )
    };
    v_cur
        .tla_expr_eq(&v_nxt, vars.span().unwrap_or_default())
        .map_err(EvalError::with_liveness_runtime_err)
}

#[allow(clippy::too_many_arguments)]
fn eval_single_edge_preds(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    u: usize,
    state_u: &State,
    state_v: &State,
    preds: &[EdgePred],
    state_atom_vals: &[Vec<bool>],
) -> EvalResult<Vec<bool>> {
    let mut vals = vec![false; preds.len()];
    for (idx, pred) in preds.iter().enumerate() {
        vals[idx] = match pred {
            EdgePred::BoxAction {
                action,
                vars,
                bound,
                let_inst_seqs,
            } => {
                let _let_guard =
                    (!let_inst_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(let_inst_seqs));
                eval_edge_action(eval, hir, ctx, action, bound, state_u, state_v)?
                    || eval_edge_vars_eq(eval, hir, ctx, vars, bound, state_u, state_v)?
            }
            EdgePred::AngleAction {
                action,
                vars,
                bound,
                let_inst_seqs,
                wf_enabled_atom,
            } => {
                if let Some(en_id) = wf_enabled_atom
                    && !state_atom_vals[u][*en_id]
                {
                    false
                } else {
                    let _let_guard = (!let_inst_seqs.is_empty())
                        .then(|| SolverLetSeqsGuard::push(let_inst_seqs));
                    !eval_edge_vars_eq(eval, hir, ctx, vars, bound, state_u, state_v)?
                        && eval_edge_action(eval, hir, ctx, action, bound, state_u, state_v)?
                }
            }
            EdgePred::Action {
                action,
                bound,
                let_inst_seqs,
            } => {
                let _let_guard =
                    (!let_inst_seqs.is_empty()).then(|| SolverLetSeqsGuard::push(let_inst_seqs));
                eval_edge_action(eval, hir, ctx, action, bound, state_u, state_v)?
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
    state_atom_vals: &[Vec<bool>],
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
                        eval,
                        &hir,
                        ctx,
                        u,
                        state_u,
                        state_v,
                        preds,
                        state_atom_vals,
                    )?);
                }
            }
        }
        let mut stutter_vals = Vec::with_capacity(preds.len());
        for pred in preds {
            let b = match pred {
                EdgePred::BoxAction { .. } => true,
                EdgePred::AngleAction { .. } => false,
                EdgePred::Action {
                    action,
                    bound,
                    let_inst_seqs,
                } => {
                    let _let_guard = (!let_inst_seqs.is_empty())
                        .then(|| SolverLetSeqsGuard::push(let_inst_seqs));
                    eval_edge_action(eval, &hir, ctx, action, bound, state_u, state_u)?
                }
            };
            stutter_vals.push(b);
        }
        map.insert((u, u, None), stutter_vals);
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

fn tableau_has_accepting_scc(tableau: &Tableau) -> bool {
    if tableau.states.is_empty() || tableau.init_states.is_empty() {
        return false;
    }
    let allowed = vec![true; tableau.states.len()];
    let tab_adj: Vec<Vec<(usize, Option<usize>)>> = tableau
        .transitions
        .iter()
        .map(|ts| ts.iter().map(|&d| (d, None)).collect())
        .collect();
    for scc in tarjan_sccs(&tab_adj, &allowed) {
        let is_non_trivial = if scc.len() > 1 {
            true
        } else {
            let v = scc[0];
            tableau.transitions[v].contains(&v)
        };
        if !is_non_trivial {
            continue;
        }
        let buchi_ok = tableau.until_ids.iter().all(|&uid| {
            scc.iter().any(|&qid| {
                let ts = &tableau.states[qid];
                !ts.active_untils.contains(&uid) || ts.fulfilled_untils.contains(&uid)
            })
        });
        if buchi_ok {
            return true;
        }
    }
    false
}

type LassoPath = (
    Vec<(usize, Option<usize>)>,
    Option<usize>,
    Option<(usize, usize, Option<usize>)>,
);

#[allow(clippy::too_many_lines)]
fn find_fair_accepting_lasso(
    graph: &StateGraph,
    fair: &FairnessData,
    tableau: &Tableau,
    state_atom_vals: &[Vec<bool>],
    edge_atom_vals: &EdgeAtomMap,
    allow_stutter: bool,
) -> Option<LassoPath> {
    let n_tab = tableau.states.len();
    if n_tab == 0 {
        return None;
    }

    let mut prod_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut prod_nodes: Vec<(usize, usize)> = Vec::new();
    let mut parent: Vec<Option<(usize, Option<usize>)>> = Vec::new();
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
                            parent.push(Some((pid, Some(t_idx))));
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
                            parent.push(Some((pid, None)));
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
    let mut prefix_steps = Vec::new();
    let mut cur = Some(entry);
    while let Some(p) = cur {
        let e_in = parent[p].and_then(|(_, e)| e);
        prefix_steps.push((p, e_in));
        cur = parent[p].map(|(pp, _)| pp);
    }
    prefix_steps.reverse();

    let scc_set: BTreeSet<usize> = accepting_scc.iter().copied().collect();
    let mut cycle_steps = build_scc_cycle(entry, &scc_set, &prod_nodes, &prod_adj, fair, tableau);
    if cycle_steps.is_empty() {
        let trace_steps: Vec<(usize, Option<usize>)> = prefix_steps
            .iter()
            .map(|&(p, e)| (prod_nodes[p].0, e))
            .collect();
        let loop_idx = trace_steps.len().saturating_sub(1);
        return Some((trace_steps, Some(loop_idx), None));
    }

    let mut loop_start = prefix_steps.len() - 1;
    // `cycle_steps` starts at `entry` and ends at `entry`; skip duplicate initial `entry`.
    let _ = cycle_steps.remove(0);
    if cycle_steps.len() > 1 {
        let mut collapsed: Vec<(usize, Option<usize>)> = Vec::with_capacity(prefix_steps.len());
        for (i, &(p, e)) in prefix_steps.iter().enumerate() {
            if let Some(&(prev_p, _)) = collapsed.last()
                && e.is_none()
                && prod_nodes[p].0 == prod_nodes[prev_p].0
            {
                if i <= loop_start {
                    loop_start = loop_start.saturating_sub(1);
                }
                continue;
            }
            collapsed.push((p, e));
        }
        prefix_steps = collapsed;
    }
    // Drop trailing `entry` if it repeats `prefix_steps[loop_start]` identically on a pure stutter,
    // keeping its incoming edge index as `closing_edge`.
    let mut full_steps = prefix_steps;
    full_steps.extend(cycle_steps);
    let mut trace_steps: Vec<(usize, Option<usize>)> = full_steps
        .iter()
        .map(|&(p, e)| (prod_nodes[p].0, e))
        .collect();
    let mut closing_edge = None;
    if trace_steps.len() > loop_start + 1
        && trace_steps.last().map(|&(u, _)| u) == Some(trace_steps[loop_start].0)
    {
        let (last_u, last_e) = trace_steps.pop().expect("non-empty");
        let prev_u = trace_steps.last().expect("non-empty").0;
        closing_edge = Some((prev_u, last_u, last_e));
    }
    Some((trace_steps, Some(loop_start), closing_edge))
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
    let n = adj.len();
    let mut index: usize = 0;
    let mut indices: Vec<Option<usize>> = vec![None; n];
    let mut lowlink: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut frames: Vec<(usize, usize)> = Vec::new();

    for (start_v, &is_allowed) in allowed.iter().enumerate().take(n) {
        if !is_allowed || indices[start_v].is_some() {
            continue;
        }
        indices[start_v] = Some(index);
        lowlink[start_v] = index;
        index += 1;
        stack.push(start_v);
        on_stack[start_v] = true;
        frames.push((start_v, 0));

        while let Some(&mut (v, ref mut edge_idx)) = frames.last_mut() {
            let edges = &adj[v];
            if *edge_idx < edges.len() {
                let w = edges[*edge_idx].0;
                *edge_idx += 1;
                if !allowed[w] {
                    continue;
                }
                if indices[w].is_none() {
                    indices[w] = Some(index);
                    lowlink[w] = index;
                    index += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w].expect("indexed"));
                }
            } else {
                if Some(lowlink[v]) == indices[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(scc);
                }
                frames.pop();
                if let Some(&(parent, _)) = frames.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
            }
        }
    }
    sccs
}

fn build_scc_cycle(
    entry: usize,
    scc_set: &BTreeSet<usize>,
    prod_nodes: &[(usize, usize)],
    prod_adj: &[Vec<(usize, Option<usize>)>],
    fair: &FairnessData,
    tableau: &Tableau,
) -> Vec<(usize, Option<usize>)> {
    let mut cycle: Vec<(usize, Option<usize>)> = vec![(entry, None)];
    let mut cur = entry;

    // Ensure at least one step if self-loop exists, and visit every required Büchi node.
    for &uid in &tableau.until_ids {
        let already = cycle.iter().any(|&(p, _)| {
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
            cur = cycle.last().expect("non-empty").0;
        }
    }

    // Visit at least one satisfying transition/state for each fairness constraint in the SCC.
    for f_idx in 0..fair.is_strong.len() {
        let has_disabled = !fair.is_strong[f_idx]
            && cycle
                .iter()
                .any(|&(p, _)| !fair.enabled[prod_nodes[p].0][f_idx]);
        if has_disabled {
            continue;
        }
        let has_edge_taken = cycle.windows(2).any(|w| {
            let u = prod_nodes[w[0].0].0;
            let v = prod_nodes[w[1].0].0;
            w[1].1.is_some_and(|t_idx| {
                fair.taken_edges
                    .get(&(u, v, t_idx))
                    .is_some_and(|flags| flags[f_idx])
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
            cur = cycle.last().expect("non-empty").0;
            continue;
        }
        if let Some((src, dst, e_idx)) =
            find_fair_edge_in_scc(scc_set, prod_nodes, prod_adj, fair, f_idx)
            && let Some(seg) = bfs_in_scc(cur, scc_set, prod_adj, |p| p == src)
        {
            cycle.extend_from_slice(&seg[1..]);
            cycle.push((dst, e_idx));
            cur = dst;
        }
    }

    if cycle.len() == 1 {
        if let Some(&(_, e_idx)) = prod_adj[cur].iter().find(|&&(dst, _)| dst == entry) {
            cycle.push((entry, e_idx));
            return cycle;
        }
        if let Some(&(dst, e_idx)) = prod_adj[cur].iter().find(|&&(d, _)| scc_set.contains(&d)) {
            cycle.push((dst, e_idx));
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
) -> Option<(usize, usize, Option<usize>)> {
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
                    return Some((src, dst, Some(t_idx)));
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
) -> Option<Vec<(usize, Option<usize>)>>
where
    F: Fn(usize) -> bool,
{
    if target(start) {
        return Some(vec![(start, None)]);
    }
    let mut queue = VecDeque::new();
    let mut prev: HashMap<usize, (usize, Option<usize>)> = HashMap::new();
    queue.push_back(start);
    prev.insert(start, (start, None));

    while let Some(u) = queue.pop_front() {
        for &(v, e_idx) in &prod_adj[u] {
            if !scc_set.contains(&v) || prev.contains_key(&v) {
                continue;
            }
            prev.insert(v, (u, e_idx));
            if target(v) {
                let mut path = Vec::new();
                let mut c = v;
                while c != start {
                    let (p, edge) = prev[&c];
                    path.push((c, edge));
                    c = p;
                }
                path.push((start, None));
                path.reverse();
                return Some(path);
            }
            queue.push_back(v);
        }
    }
    None
}

#[cfg(test)]
mod f6_tarjan_tests {
    use super::tarjan_sccs;

    #[test]
    fn f6_tarjan_sccs_handles_150k_chain_and_cycle_without_stack_overflow() {
        const N: usize = 150_000;
        let mut dag_adj = vec![Vec::new(); N];
        for (i, edges) in dag_adj.iter_mut().enumerate().take(N - 1) {
            edges.push((i + 1, None));
        }
        let allowed = vec![true; N];
        let sccs = tarjan_sccs(&dag_adj, &allowed);
        assert_eq!(sccs.len(), N, "150k chain must yield 150k singleton SCCs");

        let mut cycle_adj = dag_adj;
        cycle_adj[N - 1].push((0, None));
        let cycle_sccs = tarjan_sccs(&cycle_adj, &allowed);
        assert_eq!(cycle_sccs.len(), 1, "150k cycle must yield 1 giant SCC");
        assert_eq!(cycle_sccs[0].len(), N);
    }
}
