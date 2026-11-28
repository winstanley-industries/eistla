//! Level-synchronous parallel BFS model checker using [`FpSet128`].
//!
//! Computes canonical 128-bit fingerprints via [`EvalContext::canonical_fp128`]
//! for `FpSet128` deduplication while storing un-permuted [`State`]s in the
//! exploration frontier and `ParentStore` for shortest counterexample traces.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use eistla_ir::{
    CheckOutcome, CheckStats, EvalContext, EvalError, EvalErrorKind, EvalResult, PropertyChecks,
    RunConfig, Span, SpecEvaluator, State, TraceState, Value, Violation, classify_cfg_checks,
    eval_box_action_check,
};

use crate::eval::{
    ResolvedSpec, check_assumptions, generate_init_dispatch, generate_next_dispatch,
    resolve_spec_directives,
};
use crate::fpset::FpSet128;
use crate::liveness::{StateGraph, check_liveness_exprs_with_quantified};

pub(crate) struct ParentEntry {
    parent: u32,
    action_label: String,
    state: State,
}

struct DiscoveredChild {
    parent_id: u32,
    action_label: String,
    state: State,
    fp: u128,
}

struct LevelOutput {
    children: Vec<DiscoveredChild>,
    edges: Vec<(usize, u128)>,
    edge_targets: Vec<(usize, u128, State)>,
    generated: u64,
    violation: Option<Violation>,
}

/// Runs exhaustive single-node parallel BFS model checking.
///
/// Checks `ASSUME`s, initial states, `INVARIANTS`, `box_invariants` (`[]P`),
/// `init_checks`, `action_props` (`[][A]_v`), optional deadlock checking, and
/// finite-state `liveness` properties via Tarjan SCC.
///
/// # Panics
///
/// Panics if more than `u32::MAX` distinct states are stored or if an internal
/// worker mutex is poisoned.
#[must_use]
pub fn run_bfs(eval: &dyn SpecEvaluator, ctx: &dyn EvalContext, cfg: &RunConfig) -> CheckOutcome {
    let start = Instant::now();
    let spec = eval.spec();
    let resolve_op = |op| ctx.resolve_op(op);

    let resolved = match resolve_spec_directives(spec, ctx.cfg(), &resolve_op) {
        Ok(r) => r,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };
    let checks = match classify_cfg_checks(spec, ctx.cfg(), &resolve_op) {
        Ok(c) => c,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };

    if let Some(outcome) = check_constant_checks(eval, ctx, &checks, &start) {
        return outcome;
    }

    if let Some(violation) = check_assumptions(eval, ctx) {
        return CheckOutcome::Violated(
            violation,
            CheckStats {
                duration_ms: duration_ms(&start),
                ..CheckStats::default()
            },
        );
    }

    let check_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let track_liveness = !checks.liveness.is_empty();
    let fpset = FpSet128::new();

    let mut parent_store: Vec<ParentEntry> = Vec::new();
    let mut frontier: Vec<u32> = Vec::new();
    let mut fp_to_id: HashMap<u128, usize> = HashMap::new();
    let mut liveness_init_ids: Vec<usize> = Vec::new();
    let mut liveness_edges: Vec<(usize, usize)> = Vec::new();
    let mut liveness_edge_targets: Vec<(usize, usize, State)> = Vec::new();
    let mut states_generated: u64 = 0;

    if let Some(outcome) = collect_initial_states(
        eval,
        ctx,
        &resolved,
        &checks,
        &fpset,
        &mut parent_store,
        &mut frontier,
        &mut fp_to_id,
        &mut liveness_init_ids,
        &mut states_generated,
        track_liveness,
        &start,
    ) {
        return outcome;
    }

    let (states_generated, max_depth) = match run_bfs_loop(
        eval,
        ctx,
        &resolved,
        &checks,
        &fpset,
        &mut parent_store,
        &mut frontier,
        &mut fp_to_id,
        &mut liveness_edges,
        &mut liveness_edge_targets,
        check_deadlock,
        track_liveness,
        cfg.workers.max(1),
        states_generated,
        &start,
    ) {
        Ok(res) => res,
        Err(outcome) => return *outcome,
    };

    let final_stats = CheckStats {
        states_generated,
        distinct_states: fpset.len(),
        queue_left: 0,
        max_depth,
        states_checked: fpset.len(),
        duration_ms: duration_ms(&start),
    };

    if track_liveness {
        let graph = build_state_graph(
            &parent_store,
            liveness_init_ids,
            &liveness_edges,
            liveness_edge_targets,
        );
        if let Some(violation) = run_bfs_liveness_check(eval, ctx, &graph, &resolved, &checks) {
            return CheckOutcome::Violated(violation, final_stats);
        }
    }

    if let Some(violation) = check_postcondition(eval, ctx, &resolved) {
        return CheckOutcome::Violated(violation, final_stats);
    }

    CheckOutcome::Success(final_stats)
}

fn run_bfs_liveness_check(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
) -> Option<Violation> {
    match check_liveness_exprs_with_quantified(
        eval,
        ctx,
        graph,
        &resolved.fairness,
        &resolved.quantified_fairness,
        &checks.liveness_exprs,
    ) {
        Ok(violation) => violation,
        Err(err) => Some(eval_err_to_violation(&err, 77, false, Vec::new())),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bfs_loop(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &mut Vec<ParentEntry>,
    frontier: &mut Vec<u32>,
    fp_to_id: &mut HashMap<u128, usize>,
    liveness_edges: &mut Vec<(usize, usize)>,
    liveness_edge_targets: &mut Vec<(usize, usize, State)>,
    check_deadlock: bool,
    track_liveness: bool,
    num_workers: usize,
    mut states_generated: u64,
    start: &Instant,
) -> Result<(u64, usize), Box<CheckOutcome>> {
    let mut max_depth: usize = 0;
    while !frontier.is_empty() {
        let outputs = expand_level(
            eval,
            ctx,
            resolved,
            checks,
            fpset,
            parent_store,
            frontier,
            check_deadlock,
            track_liveness,
            num_workers,
        );

        let mut next_frontier = Vec::new();
        let mut pending_edges: Vec<(usize, u128)> = Vec::new();
        let mut pending_edge_targets: Vec<(usize, u128, State)> = Vec::new();
        let mut first_violation: Option<Violation> = None;

        for out in outputs {
            states_generated += out.generated;
            if first_violation.is_none() && out.violation.is_some() {
                first_violation = out.violation;
            }
            for child in out.children {
                let child_id = u32::try_from(parent_store.len()).expect("state count fits u32");
                if track_liveness {
                    fp_to_id.insert(child.fp, child_id as usize);
                }
                parent_store.push(ParentEntry {
                    parent: child.parent_id,
                    action_label: child.action_label,
                    state: child.state,
                });
                next_frontier.push(child_id);
            }
            if track_liveness {
                pending_edges.extend(out.edges);
                pending_edge_targets.extend(out.edge_targets);
            }
        }

        if let Some(violation) = first_violation {
            return Err(Box::new(CheckOutcome::Violated(
                violation,
                CheckStats {
                    states_generated,
                    distinct_states: fpset.len(),
                    queue_left: next_frontier.len(),
                    max_depth,
                    states_checked: fpset.len(),
                    duration_ms: duration_ms(start),
                },
            )));
        }

        if track_liveness {
            for (src_id, dst_fp) in pending_edges {
                if let Some(&dst_id) = fp_to_id.get(&dst_fp) {
                    liveness_edges.push((src_id, dst_id));
                }
            }
            for (src_id, dst_fp, target_state) in pending_edge_targets {
                if let Some(&dst_id) = fp_to_id.get(&dst_fp) {
                    liveness_edge_targets.push((src_id, dst_id, target_state));
                }
            }
        }

        if !next_frontier.is_empty() {
            max_depth += 1;
        }
        *frontier = next_frontier;
    }
    Ok((states_generated, max_depth))
}

#[allow(clippy::too_many_arguments)]
fn collect_initial_states(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &mut Vec<ParentEntry>,
    frontier: &mut Vec<u32>,
    fp_to_id: &mut HashMap<u128, usize>,
    liveness_init_ids: &mut Vec<usize>,
    states_generated: &mut u64,
    track_liveness: bool,
    start: &Instant,
) -> Option<CheckOutcome> {
    let init_states = match generate_init_dispatch(eval, ctx, resolved) {
        Ok(states) => states,
        Err(err) => {
            return Some(CheckOutcome::Violated(
                eval_err_to_violation(&err, 75, true, Vec::new()),
                CheckStats {
                    duration_ms: duration_ms(start),
                    ..CheckStats::default()
                },
            ));
        }
    };

    for s0 in init_states {
        *states_generated += 1;
        let trace_init = vec![TraceState {
            action_label: "Initial predicate".to_owned(),
            state: s0.clone(),
        }];

        if let Some(violation) =
            check_init_props_and_invariants(eval, ctx, checks, &s0, &trace_init)
        {
            return Some(CheckOutcome::Violated(
                violation,
                CheckStats {
                    states_generated: *states_generated,
                    distinct_states: fpset.len(),
                    duration_ms: duration_ms(start),
                    ..CheckStats::default()
                },
            ));
        }

        match eval_constraints(eval, ctx, &resolved.constraints, &s0) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(err) => {
                return Some(CheckOutcome::Violated(
                    eval_err_to_violation(&err, 75, true, trace_init),
                    CheckStats {
                        states_generated: *states_generated,
                        distinct_states: fpset.len(),
                        duration_ms: duration_ms(start),
                        ..CheckStats::default()
                    },
                ));
            }
        }

        let fp = match compute_state_fp(eval, ctx, resolved, &s0) {
            Ok(fp) => fp,
            Err(err) => {
                return Some(CheckOutcome::Violated(
                    eval_err_to_violation(&err, 75, true, Vec::new()),
                    CheckStats {
                        states_generated: *states_generated,
                        distinct_states: fpset.len(),
                        duration_ms: duration_ms(start),
                        ..CheckStats::default()
                    },
                ));
            }
        };

        if !fpset.insert(fp) {
            continue;
        }

        let sid = u32::try_from(parent_store.len()).expect("state count fits u32");
        if track_liveness {
            fp_to_id.insert(fp, sid as usize);
            liveness_init_ids.push(sid as usize);
        }
        parent_store.push(ParentEntry {
            parent: u32::MAX,
            action_label: "Initial predicate".to_owned(),
            state: s0,
        });
        frontier.push(sid);
    }

    None
}

fn check_init_props_and_invariants(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    s0: &State,
    trace_init: &[TraceState],
) -> Option<Violation> {
    for (prop_name, init_expr, span) in &checks.init_checks {
        match eval_bool_hir(eval, ctx, init_expr, s0, *span) {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::ActionProperty {
                    label: prop_name.clone(),
                    span: Some(*span),
                    in_init: true,
                    trace: trace_init.to_vec(),
                });
            }
            Err(err) => {
                return Some(eval_err_to_violation(&err, 75, true, trace_init.to_vec()));
            }
        }
    }
    check_state_invariants(eval, ctx, checks, s0, true, trace_init)
}

pub(crate) fn check_postcondition(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
) -> Option<Violation> {
    let post_op = resolved.postcondition?;
    match eval.eval_op(ctx, post_op, &[], None, false, &[]) {
        Ok(Value::Bool(true)) => None,
        Ok(Value::Bool(false)) => Some(Violation::EvalFailure {
            exit_code: 75,
            message: "POSTCONDITION evaluated to FALSE".to_owned(),
            trace: Vec::new(),
        }),
        Ok(_) => Some(Violation::EvalFailure {
            exit_code: 75,
            message: "POSTCONDITION did not evaluate to BOOLEAN".to_owned(),
            trace: Vec::new(),
        }),
        Err(err) => Some(eval_err_to_violation(&err, 75, false, Vec::new())),
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_level(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &[ParentEntry],
    frontier: &[u32],
    check_deadlock: bool,
    track_liveness: bool,
    num_workers: usize,
) -> Vec<LevelOutput> {
    if num_workers <= 1 || frontier.len() < 4 {
        let abort = AtomicBool::new(false);
        return vec![expand_range(
            eval,
            ctx,
            resolved,
            checks,
            fpset,
            parent_store,
            frontier,
            0..frontier.len(),
            check_deadlock,
            track_liveness,
            &abort,
        )];
    }

    let cursor = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let chunk = (frontier.len() / (num_workers * 8)).clamp(1, 64);
    let outputs = Mutex::new(Vec::with_capacity(num_workers));
    let actual_workers = num_workers.min(frontier.len());

    std::thread::scope(|s| {
        for _ in 0..actual_workers {
            s.spawn(|| {
                let mut local = LevelOutput {
                    children: Vec::new(),
                    edges: Vec::new(),
                    edge_targets: Vec::new(),
                    generated: 0,
                    violation: None,
                };
                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                    if start >= frontier.len() {
                        break;
                    }
                    let end = (start + chunk).min(frontier.len());
                    let sub = expand_range(
                        eval,
                        ctx,
                        resolved,
                        checks,
                        fpset,
                        parent_store,
                        frontier,
                        start..end,
                        check_deadlock,
                        track_liveness,
                        &abort,
                    );
                    local.generated += sub.generated;
                    local.children.extend(sub.children);
                    local.edges.extend(sub.edges);
                    local.edge_targets.extend(sub.edge_targets);
                    if sub.violation.is_some() {
                        local.violation = sub.violation;
                        abort.store(true, Ordering::Release);
                        break;
                    }
                }
                outputs.lock().expect("worker mutex poisoned").push(local);
            });
        }
    });

    outputs.into_inner().expect("worker mutex poisoned")
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn expand_range(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &[ParentEntry],
    frontier: &[u32],
    range: std::ops::Range<usize>,
    check_deadlock: bool,
    track_liveness: bool,
    abort: &AtomicBool,
) -> LevelOutput {
    let mut out = LevelOutput {
        children: Vec::new(),
        edges: Vec::new(),
        edge_targets: Vec::new(),
        generated: 0,
        violation: None,
    };
    let spec = eval.spec();

    for idx in range {
        if abort.load(Ordering::Relaxed) {
            break;
        }
        let sid = frontier[idx];
        let state = &parent_store[sid as usize].state;

        let transitions = match generate_next_dispatch(eval, ctx, resolved, state) {
            Ok(trs) => trs,
            Err(err) => {
                let trace = reconstruct_trace(parent_store, sid);
                let code = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                    14
                } else {
                    75
                };
                out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                abort.store(true, Ordering::Release);
                return out;
            }
        };

        if transitions.is_empty() {
            if check_deadlock {
                let trace = reconstruct_trace(parent_store, sid);
                out.violation = Some(Violation::Deadlock { trace });
                abort.store(true, Ordering::Release);
                return out;
            }
            continue;
        }

        let has_constraints =
            !resolved.action_constraints.is_empty() || !resolved.constraints.is_empty();
        for tr in transitions {
            if abort.load(Ordering::Relaxed) {
                return out;
            }
            let make_label =
                || format_action_label(tr.action_name.as_deref(), tr.span, &spec.module_names);

            for prop in &checks.action_props {
                match eval_box_action_check(eval, ctx, prop, state, &tr.state) {
                    Ok(true) => {}
                    Ok(false) => {
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        out.violation = Some(Violation::ActionProperty {
                            label: prop.display_label.clone(),
                            span: prop.span,
                            in_init: false,
                            trace,
                        });
                        abort.store(true, Ordering::Release);
                        return out;
                    }
                    Err(err) => {
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        let code = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                            14
                        } else {
                            77
                        };
                        out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                        abort.store(true, Ordering::Release);
                        return out;
                    }
                }
            }

            out.generated += 1;
            if has_constraints {
                if let Some(violation) =
                    check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, || {
                        let mut child_trace = reconstruct_trace(parent_store, sid);
                        child_trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state.clone(),
                        });
                        child_trace
                    })
                {
                    out.violation = Some(violation);
                    abort.store(true, Ordering::Release);
                    return out;
                }

                match eval_action_constraints(
                    eval,
                    ctx,
                    &resolved.action_constraints,
                    state,
                    &tr.state,
                ) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(err) => {
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        let code = constraint_err_code(&err);
                        out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                        abort.store(true, Ordering::Release);
                        return out;
                    }
                }

                match eval_constraints(eval, ctx, &resolved.constraints, &tr.state) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(err) => {
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        let code = constraint_err_code(&err);
                        out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                        abort.store(true, Ordering::Release);
                        return out;
                    }
                }
            }

            let fp = match compute_state_fp(eval, ctx, resolved, &tr.state) {
                Ok(fp) => fp,
                Err(err) => {
                    let mut trace = reconstruct_trace(parent_store, sid);
                    trace.push(TraceState {
                        action_label: make_label(),
                        state: tr.state,
                    });
                    out.violation = Some(eval_err_to_violation(&err, 75, false, trace));
                    abort.store(true, Ordering::Release);
                    return out;
                }
            };

            if track_liveness {
                out.edges.push((sid as usize, fp));
                if !ctx.symmetry_perms().is_empty() {
                    out.edge_targets.push((sid as usize, fp, tr.state.clone()));
                }
            }

            if fpset.insert(fp) {
                if !has_constraints
                    && let Some(violation) =
                        check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, || {
                            let mut child_trace = reconstruct_trace(parent_store, sid);
                            child_trace.push(TraceState {
                                action_label: make_label(),
                                state: tr.state.clone(),
                            });
                            child_trace
                        })
                {
                    out.violation = Some(violation);
                    abort.store(true, Ordering::Release);
                    return out;
                }
                out.children.push(DiscoveredChild {
                    parent_id: sid,
                    action_label: make_label(),
                    state: tr.state,
                    fp,
                });
            }
        }
    }

    out
}

fn build_state_graph(
    parent_store: &[ParentEntry],
    init_indices: Vec<usize>,
    edges: &[(usize, usize)],
    raw_edge_targets: Vec<(usize, usize, State)>,
) -> StateGraph {
    let states: Vec<State> = parent_store.iter().map(|e| e.state.clone()).collect();
    let mut adj = vec![Vec::new(); states.len()];
    for &(u, v) in edges {
        adj[u].push(v);
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut edge_targets: HashMap<(usize, usize), Vec<State>> = HashMap::new();
    for (u, v, target_state) in raw_edge_targets {
        let entry = edge_targets.entry((u, v)).or_default();
        if !entry.contains(&target_state) {
            entry.push(target_state);
        }
    }
    StateGraph {
        states,
        init_indices,
        adj,
        edge_targets,
    }
}

pub(crate) fn reconstruct_trace(parent_store: &[ParentEntry], mut sid: u32) -> Vec<TraceState> {
    let mut rev = Vec::new();
    while sid != u32::MAX {
        let entry = &parent_store[sid as usize];
        rev.push(TraceState {
            action_label: entry.action_label.clone(),
            state: entry.state.clone(),
        });
        sid = entry.parent;
    }
    rev.reverse();
    rev
}

pub(crate) fn format_action_label(
    name: Option<&str>,
    span: Option<Span>,
    module_names: &[String],
) -> String {
    match (name, span) {
        (Some(n), Some(sp)) => format!("{n} {}", sp.format_tlc(module_names)),
        (Some(n), None) => n.to_owned(),
        (None, Some(sp)) => format!("Action {}", sp.format_tlc(module_names)),
        (None, None) => "Action".to_owned(),
    }
}

pub(crate) fn compute_state_fp(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    state: &State,
) -> EvalResult<u128> {
    if let Some(view_op) = resolved.view {
        let view_val = eval.eval_op(ctx, view_op, &state.0, None, false, &[])?;
        let projected = State(Box::from([view_val]));
        ctx.canonical_fp128(&projected)
    } else {
        ctx.canonical_fp128(state)
    }
}

pub(crate) fn eval_constraints(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    constraints: &[eistla_ir::OpId],
    state: &State,
) -> EvalResult<bool> {
    for &op in constraints {
        let val = eval.eval_op(ctx, op, &state.0, None, false, &[])?;
        match val {
            Value::Bool(true) => {}
            Value::Bool(false) => return Ok(false),
            _ => {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "CONSTRAINT must evaluate to BOOLEAN".to_owned(),
                    },
                    eval.spec().op(op).span,
                ));
            }
        }
    }
    Ok(true)
}

pub(crate) fn eval_action_constraints(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    constraints: &[eistla_ir::OpId],
    state: &State,
    next_state: &State,
) -> EvalResult<bool> {
    if constraints.is_empty() {
        return Ok(true);
    }
    let next_partial: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
    for &op in constraints {
        let val = eval.eval_op(ctx, op, &state.0, Some(&next_partial), false, &[])?;
        match val {
            Value::Bool(true) => {}
            Value::Bool(false) => return Ok(false),
            _ => {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "ACTION_CONSTRAINT must evaluate to BOOLEAN".to_owned(),
                    },
                    eval.spec().op(op).span,
                ));
            }
        }
    }
    Ok(true)
}

pub(crate) fn check_state_invariants_lazy<F>(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    in_init: bool,
    make_trace: F,
) -> Option<Violation>
where
    F: FnOnce() -> Vec<TraceState>,
{
    let inv_err_code = if in_init { 75 } else { 76 };
    for (name, inv_op) in &checks.invariants {
        match eval.eval_op(ctx, *inv_op, &state.0, None, false, &[]) {
            Ok(Value::Bool(true)) => {}
            Ok(Value::Bool(false)) => {
                return Some(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: make_trace(),
                });
            }
            Ok(_) => {
                return Some(Violation::EvalFailure {
                    exit_code: inv_err_code,
                    message: format!("Invariant `{name}` did not evaluate to BOOLEAN"),
                    trace: make_trace(),
                });
            }
            Err(err) => {
                return Some(eval_err_to_violation(
                    &err,
                    inv_err_code,
                    in_init,
                    make_trace(),
                ));
            }
        }
    }

    for (name, expr, span) in &checks.box_invariants {
        match eval_bool_hir(eval, ctx, expr, state, *span) {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: make_trace(),
                });
            }
            Err(err) => {
                return Some(eval_err_to_violation(
                    &err,
                    inv_err_code,
                    in_init,
                    make_trace(),
                ));
            }
        }
    }

    None
}

pub(crate) fn check_state_invariants(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    in_init: bool,
    trace: &[TraceState],
) -> Option<Violation> {
    check_state_invariants_lazy(eval, ctx, checks, state, in_init, || trace.to_vec())
}

pub(crate) fn eval_bool_hir(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    expr: &eistla_ir::HirExpr,
    state: &State,
    span: Span,
) -> EvalResult<bool> {
    let val = eval.eval_hir(ctx, expr, &state.0, None, false)?;
    match val {
        Value::Bool(b) => Ok(b),
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: "Expected BOOLEAN value".to_owned(),
            },
            span,
        )),
    }
}

pub(crate) fn constraint_err_code(err: &EvalError) -> i32 {
    if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
        14
    } else {
        75
    }
}

/// Evaluates constant-level `INVARIANTS` and `PROPERTIES` prior to initial-state
/// generation, matching TLC's `151` (`The invariant/property of <Name> is equal to FALSE`)
/// and `75` runtime error semantics.
#[must_use]
pub fn check_constant_checks(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    start: &Instant,
) -> Option<CheckOutcome> {
    eistla_ir::eval_constant_checks(eval, ctx, checks, duration_ms(start))
}

pub(crate) fn eval_err_to_violation(
    err: &EvalError,
    default_code: i32,
    in_init: bool,
    trace: Vec<TraceState>,
) -> Violation {
    match &err.kind {
        EvalErrorKind::AssertFailed { .. } => Violation::AssertFailure {
            exit_code: default_code,
            message: err.message(),
            trace,
            in_init,
        },
        EvalErrorKind::UnsupportedTemporal { .. } => Violation::EvalFailure {
            exit_code: 255,
            message: err.message(),
            trace: Vec::new(),
        },
        _ => Violation::EvalFailure {
            exit_code: default_code,
            message: err.message(),
            trace,
        },
    }
}

fn duration_ms(start: &Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
