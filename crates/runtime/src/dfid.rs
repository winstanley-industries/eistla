//! Depth-First Iterative Deepening (`-dfid <N>`) single-worker model checker.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use eistla_ir::{
    CheckOutcome, CheckStats, CoverageEntry, CoverageStats, EvalContext, EvalErrorKind, EvalResult,
    PropertyChecks, RunConfig, SpecEvaluator, State, TlcActionInfo, TraceState, Transition,
    Violation, eval_box_action_check,
};

use crate::bfs::{
    DumpCollector, check_postcondition, check_state_invariants_all, check_state_invariants_lazy,
    compute_state_fp, constraint_err_code, eval_action_constraints, eval_all_state_constraints,
    eval_bool_hir, eval_err_to_violation, format_action_label, is_inv_type_err_violation,
    is_terminal_state, outcome_with_prior, record_violation_dedup, write_dump_output,
};
use crate::eval::{
    ResolvedSpec, TlcScopeGuard, TlcScopeState, generate_init_dispatch, generate_next_dispatch_with,
};
use crate::fpset::FpSet128;

struct DfidChild {
    fp: u128,
    state: State,
    action_label: String,
}

struct DfidFrame {
    fp: u128,
    state: State,
    action_label: String,
    depth: usize,
    children: Vec<DfidChild>,
    next_child_idx: usize,
    initialized: bool,
}

struct DfidTraceProvider<'a> {
    stack: &'a [DfidFrame],
    extra_child: Option<(String, &'a State)>,
    incoming: Option<TlcActionInfo>,
    outgoing: Option<TlcActionInfo>,
}

impl eistla_ir::TlcTraceProvider for DfidTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        let mut tr: Vec<TraceState> = self
            .stack
            .iter()
            .map(|f| TraceState {
                action_label: f.action_label.clone(),
                state: f.state.clone(),
            })
            .collect();
        if let Some((lbl, st)) = &self.extra_child {
            tr.push(TraceState {
                action_label: lbl.clone(),
                state: (*st).clone(),
            });
        }
        Ok(tr)
    }

    fn current_action(&self, primed: bool) -> Option<TlcActionInfo> {
        if primed {
            self.outgoing.clone()
        } else {
            self.incoming.clone()
        }
    }

    fn behavior_actions(&self) -> Option<Vec<(String, i64)>> {
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for f in self.stack {
            if f.action_label != "Initial predicate" {
                let name = f
                    .action_label
                    .split(" line ")
                    .next()
                    .unwrap_or(&f.action_label);
                if !name.is_empty() {
                    *counts.entry(name.to_owned()).or_insert(0) += 1;
                }
            }
        }
        if let Some((lbl, _)) = &self.extra_child
            && lbl != "Initial predicate"
        {
            let name = lbl.split(" line ").next().unwrap_or(lbl);
            if !name.is_empty() {
                *counts.entry(name.to_owned()).or_insert(0) += 1;
            }
        }
        Some(counts.into_iter().collect())
    }
}

fn stack_to_trace(stack: &[DfidFrame]) -> Vec<TraceState> {
    stack
        .iter()
        .map(|f| TraceState {
            action_label: f.action_label.clone(),
            state: f.state.clone(),
        })
        .collect()
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn run_dfid(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    max_depth: usize,
    start: &Instant,
) -> CheckOutcome {
    let mut dump_collector = cfg.dump.as_ref().map(|_| DumpCollector::new());
    let mut search_started = false;
    let outcome = run_dfid_inner(
        eval,
        ctx,
        cfg,
        resolved,
        checks,
        max_depth,
        start,
        dump_collector.as_mut(),
        &mut search_started,
    );
    if let Some(ref dc) = dump_collector
        && let Some(ref dump_cfg) = cfg.dump
    {
        match outcome {
            CheckOutcome::Success(_) | CheckOutcome::CompletedWithViolations(_, _) => {
                if let Err(msg) = write_dump_output(dump_cfg, cfg, resolved, eval, ctx, dc) {
                    return CheckOutcome::ConfigError(msg);
                }
            }
            CheckOutcome::Violated(_, _) | CheckOutcome::ViolatedWithPrior(_, _, _)
                if search_started =>
            {
                let _ = write_dump_output(dump_cfg, cfg, resolved, eval, ctx, dc);
            }
            _ => {}
        }
    }
    outcome
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_dfid_inner(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    max_depth: usize,
    start: &Instant,
    mut dump_collector: Option<&mut DumpCollector>,
    search_started: &mut bool,
) -> CheckOutcome {
    let elapsed_ms = || u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());

    if cfg.workers > 1 {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 255,
                message: "DFID only supports a single worker (-workers 1).".to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                duration_ms: elapsed_ms(),
                dfid_mode: true,
                ..CheckStats::default()
            },
        );
    }
    if !checks.liveness.is_empty() {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 255,
                message: "DFID does not support temporal liveness properties.".to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                duration_ms: elapsed_ms(),
                dfid_mode: true,
                ..CheckStats::default()
            },
        );
    }

    let spec = eval.spec();
    let check_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let all_distinct = FpSet128::new();
    let mut states_generated: u64 = 0;
    let mut init_distinct: u64 = 0;
    let mut init_generated: u64 = 0;
    let mut init_entries: Vec<(u128, State)> = Vec::new();
    let mut reported_violations: Vec<Violation> = Vec::new();
    let mut reported_keys: HashSet<String> = HashSet::new();
    let mut action_counts: HashMap<String, i64> = HashMap::new();
    let mut cov_actions: BTreeMap<String, (Option<String>, u64, u64)> = BTreeMap::new();
    let track_cov = cfg.coverage_mins.is_some();

    let build_coverage = |init_gen: u64,
                          init_dist: u64,
                          cov: &BTreeMap<String, (Option<String>, u64, u64)>|
     -> Option<CoverageStats> {
        if !track_cov {
            return None;
        }
        let mut entries = Vec::new();
        entries.push(CoverageEntry {
            name: "Init".to_owned(),
            location: None,
            generated: init_gen,
            distinct: init_dist,
        });
        for (name, (loc, gen_c, dist_c)) in cov {
            entries.push(CoverageEntry {
                name: name.clone(),
                location: loc.clone(),
                generated: *gen_c,
                distinct: *dist_c,
            });
        }
        Some(CoverageStats { entries })
    };

    if resolved.has_init {
        let init_states = {
            let _scope = TlcScopeGuard::push(TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: 0,
                queue: 0,
                rng_state: None,
            });
            match generate_init_dispatch(eval, ctx, resolved) {
                Ok(s) => s,
                Err(err) => {
                    return CheckOutcome::Violated(
                        eval_err_to_violation(&err, 75, true, Vec::new()),
                        CheckStats {
                            duration_ms: elapsed_ms(),
                            dfid_mode: true,
                            coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                            ..CheckStats::default()
                        },
                    );
                }
            }
        };

        for s0 in init_states {
            states_generated += 1;
            init_generated += 1;
            let trace_init = vec![TraceState {
                action_label: "Initial predicate".to_owned(),
                state: s0.clone(),
            }];
            let s0_fp_seed = s0.fingerprint128().unwrap_or(0);
            {
                let single_frame = [DfidFrame {
                    fp: 0,
                    state: s0.clone(),
                    action_label: "Initial predicate".to_owned(),
                    depth: 1,
                    children: Vec::new(),
                    next_child_idx: 0,
                    initialized: true,
                }];
                let init_prov = DfidTraceProvider {
                    stack: &single_frame,
                    extra_child: None,
                    incoming: Some(TlcActionInfo {
                        name: "Initial predicate".to_owned(),
                        span: None,
                        context: None,
                    }),
                    outgoing: None,
                };
                let _init_trace = eistla_ir::TlcTraceGuard::push(&init_prov);
                let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                    level: 0,
                    diameter: 1,
                    distinct: i64::try_from(all_distinct.len().saturating_add(1))
                        .unwrap_or(i64::MAX),
                    queue: 0,
                    rng_state: Some(crate::eval::mix_state_rng_seed(
                        ctx.rng_seed(),
                        s0_fp_seed,
                        0xA5A5_5A5A_u64,
                    )),
                });

                for (prop_name, init_expr, span) in &checks.init_checks {
                    match eval_bool_hir(eval, ctx, init_expr, &s0, *span) {
                        Ok(true) => {}
                        Ok(false) => {
                            let v = Violation::ActionProperty {
                                label: prop_name.clone(),
                                span: Some(*span),
                                in_init: true,
                                trace: trace_init.clone(),
                            };
                            if cfg.continue_on_error {
                                record_violation_dedup(
                                    &mut reported_violations,
                                    &mut reported_keys,
                                    v,
                                );
                            } else {
                                return CheckOutcome::Violated(
                                    v,
                                    CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    },
                                );
                            }
                        }
                        Err(err) => {
                            return CheckOutcome::Violated(
                                eval_err_to_violation(&err, 75, true, trace_init),
                                CheckStats {
                                    states_generated,
                                    distinct_states: all_distinct.len(),
                                    duration_ms: elapsed_ms(),
                                    dfid_mode: true,
                                    coverage: build_coverage(
                                        init_generated,
                                        init_distinct,
                                        &cov_actions,
                                    ),
                                    ..CheckStats::default()
                                },
                            );
                        }
                    }
                }

                if cfg.continue_on_error {
                    let (vs, fatal) =
                        check_state_invariants_all(eval, ctx, checks, &s0, true, &trace_init);
                    for v in vs {
                        record_violation_dedup(&mut reported_violations, &mut reported_keys, v);
                    }
                    if let Some(f) = fatal {
                        return CheckOutcome::Violated(
                            f,
                            CheckStats {
                                states_generated,
                                distinct_states: all_distinct.len(),
                                duration_ms: elapsed_ms(),
                                dfid_mode: true,
                                coverage: build_coverage(
                                    init_generated,
                                    init_distinct,
                                    &cov_actions,
                                ),
                                ..CheckStats::default()
                            },
                        );
                    }
                } else if let Some(v) =
                    check_state_invariants_lazy(eval, ctx, checks, &s0, true, || trace_init.clone())
                {
                    return CheckOutcome::Violated(
                        v,
                        CheckStats {
                            states_generated,
                            distinct_states: all_distinct.len(),
                            duration_ms: elapsed_ms(),
                            dfid_mode: true,
                            coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                            ..CheckStats::default()
                        },
                    );
                }

                match eval_all_state_constraints(eval, ctx, resolved, &s0) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(err) => {
                        return CheckOutcome::Violated(
                            eval_err_to_violation(&err, 75, true, trace_init),
                            CheckStats {
                                states_generated,
                                distinct_states: all_distinct.len(),
                                duration_ms: elapsed_ms(),
                                dfid_mode: true,
                                coverage: build_coverage(
                                    init_generated,
                                    init_distinct,
                                    &cov_actions,
                                ),
                                ..CheckStats::default()
                            },
                        );
                    }
                }
            }

            let fp = match compute_state_fp(eval, ctx, resolved, &s0) {
                Ok(fp) => fp,
                Err(err) => {
                    return CheckOutcome::Violated(
                        eval_err_to_violation(&err, 75, true, Vec::new()),
                        CheckStats {
                            states_generated,
                            distinct_states: all_distinct.len(),
                            duration_ms: elapsed_ms(),
                            dfid_mode: true,
                            coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                            ..CheckStats::default()
                        },
                    );
                }
            };
            if all_distinct.insert(fp) {
                init_distinct += 1;
                if let Some(ref mut dc) = dump_collector {
                    dc.record_node(fp, s0.clone(), true);
                }
                init_entries.push((fp, s0));
            }
        }
    }

    if max_depth < 2 {
        *search_started = true;
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 255,
                message: format!("DFID max depth {max_depth} must be at least 2."),
                trace: Vec::new(),
            },
            CheckStats {
                states_generated,
                distinct_states: all_distinct.len(),
                queue_left: 0,
                max_depth: 0,
                states_checked: all_distinct.len(),
                duration_ms: elapsed_ms(),
                dfid_mode: true,
                coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                ..CheckStats::default()
            },
        );
    }

    if resolved.next_op.is_none() && resolved.next_expr.is_none() {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 75,
                message: "No next state actions defined to generate successor states from."
                    .to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                states_generated,
                distinct_states: all_distinct.len(),
                duration_ms: elapsed_ms(),
                dfid_mode: true,
                coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                ..CheckStats::default()
            },
        );
    }

    let has_constraints = !resolved.action_constraints.is_empty()
        || !resolved.constraints.is_empty()
        || resolved.type_constraint.is_some();
    let mut max_depth_reached: usize = 0;
    *search_started = true;

    for limit in 2..=max_depth {
        if ctx.tlc_exit_requested() {
            break;
        }
        let mut iter_level: HashMap<u128, usize> = HashMap::new();
        let mut more_level = false;

        for (init_fp, init_state) in &init_entries {
            if ctx.tlc_exit_requested() {
                break;
            }
            let mut stack: Vec<DfidFrame> = vec![DfidFrame {
                fp: *init_fp,
                state: init_state.clone(),
                action_label: "Initial predicate".to_owned(),
                depth: 1,
                children: Vec::new(),
                next_child_idx: 0,
                initialized: false,
            }];

            while !stack.is_empty() {
                if ctx.tlc_exit_requested() {
                    break;
                }
                let frame_depth = stack.last().map_or(1, |f| f.depth);
                let frame_fp = stack.last().map_or(0, |f| f.fp);
                let is_init_frame = stack.last().is_some_and(|f| !f.initialized);

                if is_init_frame {
                    if let Some(top) = stack.last_mut() {
                        top.initialized = true;
                    }
                    if iter_level
                        .get(&frame_fp)
                        .is_some_and(|&prev| prev <= frame_depth)
                    {
                        stack.pop();
                        continue;
                    }
                    iter_level.insert(frame_fp, frame_depth);
                    if frame_depth >= limit {
                        more_level = true;
                        stack.pop();
                        continue;
                    }

                    let cur_state = stack.last().expect("non-empty stack").state.clone();
                    let cur_lbl = stack.last().expect("non-empty stack").action_label.clone();
                    let parent_fp_seed = cur_state.fingerprint128().unwrap_or(0);
                    let lvl_i64 = i64::try_from(frame_depth).unwrap_or(i64::MAX);
                    let _next_scope = TlcScopeGuard::push(TlcScopeState {
                        level: lvl_i64,
                        diameter: lvl_i64,
                        distinct: i64::try_from(all_distinct.len()).unwrap_or(i64::MAX),
                        queue: 0,
                        rng_state: Some(crate::eval::mix_state_rng_seed(
                            ctx.rng_seed(),
                            parent_fp_seed,
                            0,
                        )),
                    });
                    let parent_act_name = cur_lbl.split(" line ").next().unwrap_or("").to_owned();
                    let parent_action = TlcActionInfo {
                        name: parent_act_name,
                        span: None,
                        context: None,
                    };
                    let mut raw_transitions: Vec<Transition> = Vec::new();
                    let next_res = {
                        let prov = DfidTraceProvider {
                            stack: &stack,
                            extra_child: None,
                            incoming: Some(parent_action.clone()),
                            outgoing: None,
                        };
                        let _tg = eistla_ir::TlcTraceGuard::push(&prov);
                        generate_next_dispatch_with(eval, ctx, resolved, &cur_state, &mut |tr| {
                            raw_transitions.push(tr);
                            Ok(true)
                        })
                    };
                    if let Err(err) = next_res {
                        if ctx.tlc_exit_requested() {
                            break;
                        }
                        let trace = stack_to_trace(&stack);
                        let code = if matches!(err.kind, EvalErrorKind::UnboundVar { .. }) {
                            75
                        } else {
                            255
                        };
                        let v = eval_err_to_violation(&err, code, false, trace);
                        return CheckOutcome::Violated(
                            v,
                            CheckStats {
                                states_generated,
                                distinct_states: all_distinct.len(),
                                max_depth: max_depth_reached,
                                states_checked: all_distinct.len(),
                                duration_ms: elapsed_ms(),
                                dfid_mode: true,
                                coverage: build_coverage(
                                    init_generated,
                                    init_distinct,
                                    &cov_actions,
                                ),
                                ..CheckStats::default()
                            },
                        );
                    }

                    let any_transition = !raw_transitions.is_empty();
                    let mut children_out: Vec<DfidChild> = Vec::new();
                    let mut pending_inv_err: Option<Violation> = None;
                    let mut cur_state_had_action_prop_violation = false;

                    for tr in raw_transitions {
                        if let Some(mut first_v) = pending_inv_err.take() {
                            let mut new_code = if let Some(second_v) = check_state_invariants_lazy(
                                eval,
                                ctx,
                                checks,
                                &tr.state,
                                false,
                                Vec::new,
                            ) {
                                if cfg.continue_on_error {
                                    Some(255)
                                } else if matches!(second_v, Violation::Invariant { .. }) {
                                    Some(12)
                                } else if is_inv_type_err_violation(&second_v) {
                                    Some(76)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if new_code.is_none() && !checks.action_props.is_empty() {
                                for prop in &checks.action_props {
                                    if eval_box_action_check(eval, ctx, prop, &cur_state, &tr.state)
                                        != Ok(true)
                                    {
                                        new_code =
                                            Some(if cfg.continue_on_error { 255 } else { 13 });
                                        break;
                                    }
                                }
                            }
                            if let Some(c) = new_code {
                                if let Violation::EvalFailure { exit_code, .. } = &mut first_v {
                                    *exit_code = c;
                                }
                                let stats = CheckStats {
                                    states_generated,
                                    distinct_states: all_distinct.len(),
                                    max_depth: max_depth_reached,
                                    states_checked: all_distinct.len(),
                                    duration_ms: elapsed_ms(),
                                    dfid_mode: true,
                                    coverage: build_coverage(
                                        init_generated,
                                        init_distinct,
                                        &cov_actions,
                                    ),
                                    ..CheckStats::default()
                                };
                                return outcome_with_prior(&reported_violations, first_v, stats);
                            }
                            pending_inv_err = Some(first_v);
                            continue;
                        }

                        states_generated += 1;
                        let lbl = format_action_label(
                            tr.action_name.as_deref(),
                            tr.span,
                            &spec.module_names,
                        );
                        let act_key = tr.action_name.clone().unwrap_or_else(|| "Next".to_owned());
                        *action_counts.entry(act_key.clone()).or_insert(0) += 1;
                        let act_loc = tr.span.map(|s| s.format_tlc(&spec.module_names));
                        if track_cov {
                            let entry = cov_actions
                                .entry(act_key.clone())
                                .or_insert_with(|| (act_loc, 0, 0));
                            entry.1 += 1;
                        }

                        let child_fp_seed = tr.state.fingerprint128().unwrap_or(0);
                        let _child_scope = TlcScopeGuard::push(TlcScopeState {
                            level: lvl_i64,
                            diameter: lvl_i64.saturating_add(1),
                            distinct: i64::try_from(all_distinct.len()).unwrap_or(i64::MAX),
                            queue: 0,
                            rng_state: Some(crate::eval::mix_state_rng_seed(
                                ctx.rng_seed(),
                                child_fp_seed,
                                0xA5A5_5A5A_u64,
                            )),
                        });

                        let mut in_model = true;
                        if has_constraints {
                            match eval_action_constraints(
                                eval,
                                ctx,
                                &resolved.action_constraints,
                                &cur_state,
                                &tr.state,
                            ) {
                                Ok(true) => {}
                                Ok(false) => in_model = false,
                                Err(err) => {
                                    let mut trace = stack_to_trace(&stack);
                                    trace.push(TraceState {
                                        action_label: lbl,
                                        state: tr.state,
                                    });
                                    let code = constraint_err_code(&err);
                                    return CheckOutcome::Violated(
                                        eval_err_to_violation(&err, code, false, trace),
                                        CheckStats {
                                            states_generated,
                                            distinct_states: all_distinct.len(),
                                            max_depth: max_depth_reached,
                                            states_checked: all_distinct.len(),
                                            duration_ms: elapsed_ms(),
                                            dfid_mode: true,
                                            coverage: build_coverage(
                                                init_generated,
                                                init_distinct,
                                                &cov_actions,
                                            ),
                                            ..CheckStats::default()
                                        },
                                    );
                                }
                            }
                            if in_model {
                                match eval_all_state_constraints(eval, ctx, resolved, &tr.state) {
                                    Ok(true) => {}
                                    Ok(false) => in_model = false,
                                    Err(err) => {
                                        let mut trace = stack_to_trace(&stack);
                                        trace.push(TraceState {
                                            action_label: lbl,
                                            state: tr.state,
                                        });
                                        let code = constraint_err_code(&err);
                                        return CheckOutcome::Violated(
                                            eval_err_to_violation(&err, code, false, trace),
                                            CheckStats {
                                                states_generated,
                                                distinct_states: all_distinct.len(),
                                                max_depth: max_depth_reached,
                                                states_checked: all_distinct.len(),
                                                duration_ms: elapsed_ms(),
                                                dfid_mode: true,
                                                coverage: build_coverage(
                                                    init_generated,
                                                    init_distinct,
                                                    &cov_actions,
                                                ),
                                                ..CheckStats::default()
                                            },
                                        );
                                    }
                                }
                            }
                        }

                        if !in_model {
                            let mut child_trace = stack_to_trace(&stack);
                            child_trace.push(TraceState {
                                action_label: lbl.clone(),
                                state: tr.state.clone(),
                            });
                            if cfg.continue_on_error {
                                let (vs, fatal) = check_state_invariants_all(
                                    eval,
                                    ctx,
                                    checks,
                                    &tr.state,
                                    false,
                                    &child_trace,
                                );
                                for v in vs {
                                    record_violation_dedup(
                                        &mut reported_violations,
                                        &mut reported_keys,
                                        v,
                                    );
                                }
                                if let Some(f) = fatal {
                                    let stats = CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        max_depth: max_depth_reached,
                                        states_checked: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    };
                                    if is_inv_type_err_violation(&f) {
                                        if let Some(mut first_v) = pending_inv_err.take() {
                                            if let Violation::EvalFailure { exit_code, .. } =
                                                &mut first_v
                                            {
                                                *exit_code = 255;
                                            }
                                            return outcome_with_prior(
                                                &reported_violations,
                                                first_v,
                                                stats,
                                            );
                                        }
                                        pending_inv_err = Some(f);
                                        continue;
                                    }
                                    return if reported_violations.is_empty() {
                                        CheckOutcome::Violated(f, stats)
                                    } else {
                                        CheckOutcome::ViolatedWithPrior(
                                            reported_violations,
                                            f,
                                            stats,
                                        )
                                    };
                                }
                            } else if let Some(violation) = check_state_invariants_lazy(
                                eval,
                                ctx,
                                checks,
                                &tr.state,
                                false,
                                || child_trace.clone(),
                            ) {
                                if is_inv_type_err_violation(&violation) {
                                    pending_inv_err = Some(violation);
                                    continue;
                                }
                                return CheckOutcome::Violated(
                                    violation,
                                    CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        max_depth: max_depth_reached,
                                        states_checked: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    },
                                );
                            }
                            for prop in &checks.action_props {
                                match eval_box_action_check(eval, ctx, prop, &cur_state, &tr.state)
                                {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        let mut trace = stack_to_trace(&stack);
                                        trace.push(TraceState {
                                            action_label: lbl.clone(),
                                            state: tr.state.clone(),
                                        });
                                        let v = Violation::ActionProperty {
                                            label: prop.display_label.clone(),
                                            span: prop.span,
                                            in_init: false,
                                            trace,
                                        };
                                        if cfg.continue_on_error {
                                            cur_state_had_action_prop_violation = true;
                                            record_violation_dedup(
                                                &mut reported_violations,
                                                &mut reported_keys,
                                                v,
                                            );
                                        } else {
                                            return CheckOutcome::Violated(
                                                v,
                                                CheckStats {
                                                    states_generated,
                                                    distinct_states: all_distinct.len(),
                                                    max_depth: max_depth_reached,
                                                    states_checked: all_distinct.len(),
                                                    duration_ms: elapsed_ms(),
                                                    dfid_mode: true,
                                                    coverage: build_coverage(
                                                        init_generated,
                                                        init_distinct,
                                                        &cov_actions,
                                                    ),
                                                    ..CheckStats::default()
                                                },
                                            );
                                        }
                                    }
                                    Err(err) => {
                                        let mut trace = stack_to_trace(&stack);
                                        trace.push(TraceState {
                                            action_label: lbl,
                                            state: tr.state,
                                        });
                                        let code = if cfg.continue_on_error { 255 } else { 13 };
                                        let stats = CheckStats {
                                            states_generated,
                                            distinct_states: all_distinct.len(),
                                            max_depth: max_depth_reached,
                                            states_checked: all_distinct.len(),
                                            duration_ms: elapsed_ms(),
                                            dfid_mode: true,
                                            coverage: build_coverage(
                                                init_generated,
                                                init_distinct,
                                                &cov_actions,
                                            ),
                                            ..CheckStats::default()
                                        };
                                        return outcome_with_prior(
                                            &reported_violations,
                                            eval_err_to_violation(&err, code, false, trace),
                                            stats,
                                        );
                                    }
                                }
                            }
                            continue;
                        }

                        let child_fp = match compute_state_fp(eval, ctx, resolved, &tr.state) {
                            Ok(fp) => fp,
                            Err(err) => {
                                let mut trace = stack_to_trace(&stack);
                                trace.push(TraceState {
                                    action_label: lbl,
                                    state: tr.state,
                                });
                                return CheckOutcome::Violated(
                                    eval_err_to_violation(&err, 75, false, trace),
                                    CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        max_depth: max_depth_reached,
                                        states_checked: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    },
                                );
                            }
                        };

                        if let Some(ref mut dc) = dump_collector {
                            dc.record_edge(frame_fp, child_fp, lbl.clone());
                        }
                        let is_new = all_distinct.insert(child_fp);
                        if is_new {
                            if track_cov && let Some(entry) = cov_actions.get_mut(&act_key) {
                                entry.2 += 1;
                            }
                            if let Some(ref mut dc) = dump_collector {
                                dc.record_node(child_fp, tr.state.clone(), false);
                            }
                            let tr_action = TlcActionInfo {
                                name: tr.action_name.clone().unwrap_or_default(),
                                span: tr.span,
                                context: None,
                            };
                            let child_prov = DfidTraceProvider {
                                stack: &stack,
                                extra_child: Some((lbl.clone(), &tr.state)),
                                incoming: Some(tr_action),
                                outgoing: None,
                            };
                            let _child_tg = eistla_ir::TlcTraceGuard::push(&child_prov);
                            let mut child_trace = stack_to_trace(&stack);
                            child_trace.push(TraceState {
                                action_label: lbl.clone(),
                                state: tr.state.clone(),
                            });
                            if cfg.continue_on_error {
                                let (vs, fatal) = check_state_invariants_all(
                                    eval,
                                    ctx,
                                    checks,
                                    &tr.state,
                                    false,
                                    &child_trace,
                                );
                                for v in vs {
                                    record_violation_dedup(
                                        &mut reported_violations,
                                        &mut reported_keys,
                                        v,
                                    );
                                }
                                if let Some(f) = fatal {
                                    let stats = CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        max_depth: max_depth_reached,
                                        states_checked: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    };
                                    if is_inv_type_err_violation(&f) {
                                        if let Some(mut first_v) = pending_inv_err.take() {
                                            if let Violation::EvalFailure { exit_code, .. } =
                                                &mut first_v
                                            {
                                                *exit_code = 255;
                                            }
                                            return outcome_with_prior(
                                                &reported_violations,
                                                first_v,
                                                stats,
                                            );
                                        }
                                        pending_inv_err = Some(f);
                                        continue;
                                    }
                                    return if reported_violations.is_empty() {
                                        CheckOutcome::Violated(f, stats)
                                    } else {
                                        CheckOutcome::ViolatedWithPrior(
                                            reported_violations,
                                            f,
                                            stats,
                                        )
                                    };
                                }
                            } else if let Some(violation) = check_state_invariants_lazy(
                                eval,
                                ctx,
                                checks,
                                &tr.state,
                                false,
                                || child_trace.clone(),
                            ) {
                                if is_inv_type_err_violation(&violation) {
                                    pending_inv_err = Some(violation);
                                    continue;
                                }
                                return CheckOutcome::Violated(
                                    violation,
                                    CheckStats {
                                        states_generated,
                                        distinct_states: all_distinct.len(),
                                        max_depth: max_depth_reached,
                                        states_checked: all_distinct.len(),
                                        duration_ms: elapsed_ms(),
                                        dfid_mode: true,
                                        coverage: build_coverage(
                                            init_generated,
                                            init_distinct,
                                            &cov_actions,
                                        ),
                                        ..CheckStats::default()
                                    },
                                );
                            }
                        }

                        for prop in &checks.action_props {
                            match eval_box_action_check(eval, ctx, prop, &cur_state, &tr.state) {
                                Ok(true) => {}
                                Ok(false) => {
                                    let mut trace = stack_to_trace(&stack);
                                    trace.push(TraceState {
                                        action_label: lbl.clone(),
                                        state: tr.state.clone(),
                                    });
                                    let v = Violation::ActionProperty {
                                        label: prop.display_label.clone(),
                                        span: prop.span,
                                        in_init: false,
                                        trace,
                                    };
                                    if cfg.continue_on_error {
                                        cur_state_had_action_prop_violation = true;
                                        record_violation_dedup(
                                            &mut reported_violations,
                                            &mut reported_keys,
                                            v,
                                        );
                                    } else {
                                        return CheckOutcome::Violated(
                                            v,
                                            CheckStats {
                                                states_generated,
                                                distinct_states: all_distinct.len(),
                                                max_depth: max_depth_reached,
                                                states_checked: all_distinct.len(),
                                                duration_ms: elapsed_ms(),
                                                dfid_mode: true,
                                                coverage: build_coverage(
                                                    init_generated,
                                                    init_distinct,
                                                    &cov_actions,
                                                ),
                                                ..CheckStats::default()
                                            },
                                        );
                                    }
                                }
                                Err(err) => {
                                    let mut trace = stack_to_trace(&stack);
                                    trace.push(TraceState {
                                        action_label: lbl,
                                        state: tr.state,
                                    });
                                    let code = if cfg.continue_on_error { 255 } else { 13 };
                                    if reported_violations.is_empty() {
                                        return CheckOutcome::Violated(
                                            eval_err_to_violation(&err, code, false, trace),
                                            CheckStats {
                                                states_generated,
                                                distinct_states: all_distinct.len(),
                                                max_depth: max_depth_reached,
                                                states_checked: all_distinct.len(),
                                                duration_ms: elapsed_ms(),
                                                dfid_mode: true,
                                                coverage: build_coverage(
                                                    init_generated,
                                                    init_distinct,
                                                    &cov_actions,
                                                ),
                                                ..CheckStats::default()
                                            },
                                        );
                                    }
                                    return CheckOutcome::ViolatedWithPrior(
                                        reported_violations,
                                        eval_err_to_violation(&err, code, false, trace),
                                        CheckStats {
                                            states_generated,
                                            distinct_states: all_distinct.len(),
                                            max_depth: max_depth_reached,
                                            states_checked: all_distinct.len(),
                                            duration_ms: elapsed_ms(),
                                            dfid_mode: true,
                                            coverage: build_coverage(
                                                init_generated,
                                                init_distinct,
                                                &cov_actions,
                                            ),
                                            ..CheckStats::default()
                                        },
                                    );
                                }
                            }
                        }

                        children_out.push(DfidChild {
                            fp: child_fp,
                            state: tr.state,
                            action_label: lbl,
                        });
                    }

                    if let Some(mut first_v) = pending_inv_err.take() {
                        if cfg.continue_on_error
                            && cur_state_had_action_prop_violation
                            && let Violation::EvalFailure { exit_code, .. } = &mut first_v
                        {
                            *exit_code = 255;
                        }
                        let stats = CheckStats {
                            states_generated,
                            distinct_states: all_distinct.len(),
                            max_depth: max_depth_reached,
                            states_checked: all_distinct.len(),
                            duration_ms: elapsed_ms(),
                            dfid_mode: true,
                            coverage: build_coverage(init_generated, init_distinct, &cov_actions),
                            ..CheckStats::default()
                        };
                        return if reported_violations.is_empty() {
                            CheckOutcome::Violated(first_v, stats)
                        } else {
                            CheckOutcome::ViolatedWithPrior(reported_violations, first_v, stats)
                        };
                    }

                    if !any_transition && check_deadlock {
                        match is_terminal_state(eval, ctx, resolved.terminal, &cur_state) {
                            Ok(true) => {}
                            Ok(false) => {
                                let v = Violation::Deadlock {
                                    trace: stack_to_trace(&stack),
                                };
                                let stats = CheckStats {
                                    states_generated,
                                    distinct_states: all_distinct.len(),
                                    max_depth: max_depth_reached,
                                    states_checked: all_distinct.len(),
                                    duration_ms: elapsed_ms(),
                                    dfid_mode: true,
                                    coverage: build_coverage(
                                        init_generated,
                                        init_distinct,
                                        &cov_actions,
                                    ),
                                    ..CheckStats::default()
                                };
                                return if reported_violations.is_empty() {
                                    CheckOutcome::Violated(v, stats)
                                } else {
                                    CheckOutcome::ViolatedWithPrior(reported_violations, v, stats)
                                };
                            }
                            Err(err) => {
                                let trace = stack_to_trace(&stack);
                                let stats = CheckStats {
                                    states_generated,
                                    distinct_states: all_distinct.len(),
                                    max_depth: max_depth_reached,
                                    states_checked: all_distinct.len(),
                                    duration_ms: elapsed_ms(),
                                    dfid_mode: true,
                                    coverage: build_coverage(
                                        init_generated,
                                        init_distinct,
                                        &cov_actions,
                                    ),
                                    ..CheckStats::default()
                                };
                                let v = eval_err_to_violation(&err, 75, false, trace);
                                return if reported_violations.is_empty() {
                                    CheckOutcome::Violated(v, stats)
                                } else {
                                    CheckOutcome::ViolatedWithPrior(reported_violations, v, stats)
                                };
                            }
                        }
                    }

                    if let Some(top) = stack.last_mut() {
                        top.children = children_out;
                    }
                }

                let next_frame = if let Some(top) = stack.last_mut() {
                    if top.next_child_idx < top.children.len() {
                        let idx = top.next_child_idx;
                        top.next_child_idx += 1;
                        let child = &top.children[idx];
                        max_depth_reached = max_depth_reached.max(top.depth);
                        Some(DfidFrame {
                            fp: child.fp,
                            state: child.state.clone(),
                            action_label: child.action_label.clone(),
                            depth: top.depth + 1,
                            children: Vec::new(),
                            next_child_idx: 0,
                            initialized: false,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(nf) = next_frame {
                    stack.push(nf);
                } else {
                    stack.pop();
                }
            }
        }

        if !more_level {
            break;
        }
    }

    if let Some(meta) = eistla_ir::current_tlc_run_meta() {
        meta.states_generated
            .store(states_generated, std::sync::atomic::Ordering::Relaxed);
        meta.record_actions(&action_counts);
    }

    let final_stats = CheckStats {
        states_generated,
        distinct_states: all_distinct.len(),
        queue_left: 0,
        max_depth: max_depth_reached,
        states_checked: all_distinct.len(),
        duration_ms: elapsed_ms(),
        dfid_mode: true,
        coverage: build_coverage(init_generated, init_distinct, &cov_actions),
        ..CheckStats::default()
    };

    if let Some(violation) = check_postcondition(eval, ctx, resolved, &final_stats) {
        return CheckOutcome::Violated(violation, final_stats);
    }

    if reported_violations.is_empty() {
        CheckOutcome::Success(final_stats)
    } else {
        CheckOutcome::CompletedWithViolations(reported_violations, final_stats)
    }
}
