//! Deterministic parallel random-walk simulation engine (`-simulate`).

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use eistla_ir::{
    CheckOutcome, CheckStats, EvalContext, PropertyChecks, RunConfig, RunMode, SpecEvaluator,
    State, TraceState, Transition, Violation, classify_cfg_checks_with_ctx, eval_box_action_check,
};

use crate::bfs::{
    check_constant_checks, check_postcondition, check_state_invariants,
    check_state_invariants_lazy, constraint_err_code, eval_action_constraints,
    eval_all_state_constraints, eval_bool_hir, eval_err_to_violation, format_action_label,
    is_terminal_state, truncate_user_file,
};
use crate::eval::{
    HirEvaluator, ResolvedSpec, check_assumptions, generate_init_dispatch,
    generate_next_dispatch_with, resolve_spec_directives_with_ctx,
};
use crate::liveness::check_trace_liveness_exprs_with_assumptions;

const fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Fast 256-bit `xoshiro256**` PRNG (Blackman & Vigna 2018) with official `jump()`
/// providing non-overlapping `2^128`-step-apart streams across worker threads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    #[must_use]
    pub const fn from_seed(seed: u64) -> Self {
        let mut sm = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        let s0 = splitmix64_step(&mut sm);
        let s1 = splitmix64_step(&mut sm);
        let s2 = splitmix64_step(&mut sm);
        let s3 = splitmix64_step(&mut sm);
        Self {
            s: [s0, s1, s2, s3],
        }
    }

    pub const fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    pub const fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        let mut idx = 0usize;
        while idx < JUMP.len() {
            let j = JUMP[idx];
            let mut b = 0u32;
            while b < 64 {
                if (j & (1u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
                b += 1;
            }
            idx += 1;
        }
        self.s = [s0, s1, s2, s3];
    }

    pub fn pick_index(&mut self, len: usize) -> usize {
        if len <= 1 {
            return 0;
        }
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        usize::try_from((u128::from(self.next_u64()) * u128::from(len_u64)) >> 64).unwrap_or(0)
    }
}

#[must_use]
pub fn derive_worker_rngs(master_seed: u64, num_workers: usize) -> Vec<Xoshiro256StarStar> {
    let mut out = Vec::with_capacity(num_workers);
    let mut cur = Xoshiro256StarStar::from_seed(master_seed);
    for wid in 0..num_workers {
        if wid > 0 {
            cur.jump();
        }
        out.push(cur.clone());
    }
    out
}

pub struct SimInitTraceProvider<'a> {
    pub state: &'a State,
}

impl eistla_ir::TlcTraceProvider for SimInitTraceProvider<'_> {
    fn current_trace(&self) -> eistla_ir::EvalResult<Vec<TraceState>> {
        Ok(vec![TraceState {
            action_label: "Initial predicate".to_owned(),
            state: self.state.clone(),
        }])
    }

    fn current_action(&self, primed: bool) -> Option<eistla_ir::TlcActionInfo> {
        if primed {
            None
        } else {
            Some(eistla_ir::TlcActionInfo {
                name: "Initial predicate".to_owned(),
                span: None,
                context: None,
            })
        }
    }
}

pub struct SimTraceProvider<'a, S: std::hash::BuildHasher = std::hash::RandomState> {
    pub trace: &'a [TraceState],
    pub extra_child: Option<(String, &'a State)>,
    pub incoming: Option<eistla_ir::TlcActionInfo>,
    pub outgoing: Option<eistla_ir::TlcActionInfo>,
    pub actions: &'a std::collections::HashMap<String, i64, S>,
}

impl<S: std::hash::BuildHasher> eistla_ir::TlcTraceProvider for SimTraceProvider<'_, S> {
    fn current_trace(&self) -> eistla_ir::EvalResult<Vec<TraceState>> {
        let mut tr = self.trace.to_vec();
        if let Some((lbl, st)) = &self.extra_child {
            tr.push(TraceState {
                action_label: lbl.clone(),
                state: (*st).clone(),
            });
        }
        Ok(tr)
    }

    fn current_action(&self, primed: bool) -> Option<eistla_ir::TlcActionInfo> {
        if primed {
            self.outgoing.clone()
        } else {
            self.incoming.clone()
        }
    }

    fn behavior_actions(&self) -> Option<Vec<(String, i64)>> {
        let mut out: Vec<(String, i64)> =
            self.actions.iter().map(|(k, v)| (k.clone(), *v)).collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Some(out)
    }
}

pub fn innermost_disj_wrapper_action(
    spec: &eistla_ir::CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &eistla_ir::HirExpr,
) -> Option<(String, eistla_ir::Span)> {
    let mut cur = expr;
    let mut last: Option<(String, eistla_ir::Span)> = None;
    for _ in 0..32 {
        match cur {
            eistla_ir::HirExpr::OpCall { op, args, .. }
                if args.len() == ctx.override_skip_args(*op) =>
            {
                let resolved = ctx.resolve_op(*op);
                if ctx.resolve_op_builtin(resolved).is_some()
                    || ctx.const_op_override(resolved).is_some()
                {
                    break;
                }
                let def = spec.op(resolved);
                if def.level == eistla_ir::OpLevel::Action {
                    last = Some((def.name.clone(), def.span));
                }
                if let eistla_ir::OpBody::Expr(inner) = &def.body {
                    cur = inner;
                } else {
                    break;
                }
            }
            eistla_ir::HirExpr::Or(_, _) => return last,
            _ => break,
        }
    }
    None
}

/// Runs deterministic `-simulate` random walks across `cfg.workers` threads.
///
/// Each worker runs `traces` random walks up to `depth` steps starting from a
/// deterministic RNG derived from `(cfg.seed, worker_id)`. Checks `ASSUME`s,
/// `INVARIANTS`, `box_invariants`, `init_checks`, `action_props`, `Assert`,
/// deadlock (when enabled), and finite-trace liveness.
///
/// # Panics
///
/// Panics if an internal worker synchronization mutex is poisoned.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_simulate(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
) -> CheckOutcome {
    let start = Instant::now();
    if eistla_ir::current_tlc_run_meta().is_none_or(|m| m.user_file.is_none())
        && let Err(msg) = truncate_user_file(cfg)
    {
        return CheckOutcome::ConfigError(msg);
    }
    let spec = eval.spec();
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
    let effective_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let run_meta = eistla_ir::TlcRunMeta::from_run_config(cfg, effective_deadlock);
    let _meta_guard = eistla_ir::TlcRunMetaGuard::push(run_meta.clone());

    let resolved = match resolve_spec_directives_with_ctx(spec, ctx) {
        Ok(r) => r,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };
    let checks = match classify_cfg_checks_with_ctx(spec, ctx.cfg(), ctx) {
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

    if resolved.is_assume_only {
        if !checks.invariants.is_empty()
            || !checks.init_checks.is_empty()
            || !checks.box_invariants.is_empty()
            || !checks.action_props.is_empty()
            || !checks.liveness.is_empty()
        {
            return CheckOutcome::ConfigError(
                "Config file must specify either SPECIFICATION or INIT".to_owned(),
            );
        }
        let stats = CheckStats {
            duration_ms: duration_ms(&start),
            ..CheckStats::default()
        };
        if let Some(violation) = check_postcondition(eval, ctx, &resolved, &stats) {
            return CheckOutcome::Violated(violation, stats);
        }
        return CheckOutcome::Success(stats);
    }

    let (traces_per_worker, depth) = match cfg.mode {
        RunMode::Simulate { traces, depth } => (traces, depth),
        RunMode::Check => (100, 100),
    };

    let check_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let hir = HirEvaluator::new(Arc::new(spec.clone()));
    let next_disjuncts = resolved
        .next_expr
        .as_ref()
        .and_then(|e| hir.decompose_next_disjuncts(ctx, e));
    let fallback_disj_action = resolved
        .next_expr
        .as_ref()
        .filter(|_| next_disjuncts.is_some())
        .and_then(|e| innermost_disj_wrapper_action(spec, ctx, e));

    let raw_inits = if resolved.has_init {
        let _scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
        match generate_init_dispatch(eval, ctx, &resolved) {
            Ok(states) => states,
            Err(err) => {
                return CheckOutcome::Violated(
                    eval_err_to_violation(&err, 75, true, Vec::new()),
                    CheckStats {
                        duration_ms: duration_ms(&start),
                        ..CheckStats::default()
                    },
                );
            }
        }
    } else {
        Vec::new()
    };
    let raw_init_count = u64::try_from(raw_inits.len()).unwrap_or(u64::MAX);
    if raw_init_count == 0 {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 255,
                message: "There is no state satisfying the initial state predicate.".to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                states_checked: 0,
                duration_ms: duration_ms(&start),
                ..CheckStats::default()
            },
        );
    }

    let mut init_states = Vec::new();
    for s0 in raw_inits {
        let _inv_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: i64::try_from(init_states.len().saturating_add(1)).unwrap_or(i64::MAX),
            queue: 0,
            rng_state: None,
        });
        let trace_init = vec![TraceState {
            action_label: "Initial predicate".to_owned(),
            state: s0.clone(),
        }];
        let init_trace_prov = SimInitTraceProvider { state: &s0 };
        let init_trace_guard = eistla_ir::TlcTraceGuard::push(&init_trace_prov);
        for (prop_name, init_expr, span) in &checks.init_checks {
            match eval_bool_hir(eval, ctx, init_expr, &s0, *span) {
                Ok(true) => {}
                Ok(false) => {
                    return CheckOutcome::Violated(
                        Violation::ActionProperty {
                            label: prop_name.clone(),
                            span: Some(*span),
                            in_init: true,
                            trace: trace_init,
                        },
                        CheckStats {
                            states_checked: 1,
                            duration_ms: duration_ms(&start),
                            ..CheckStats::default()
                        },
                    );
                }
                Err(err) => {
                    return CheckOutcome::Violated(
                        eval_err_to_violation(&err, 75, true, trace_init),
                        CheckStats {
                            states_checked: 1,
                            duration_ms: duration_ms(&start),
                            ..CheckStats::default()
                        },
                    );
                }
            }
        }
        if let Some(violation) = check_state_invariants(eval, ctx, &checks, &s0, true, &trace_init)
        {
            return CheckOutcome::Violated(
                violation,
                CheckStats {
                    states_checked: 1,
                    duration_ms: duration_ms(&start),
                    ..CheckStats::default()
                },
            );
        }
        match eval_all_state_constraints(eval, ctx, &resolved, &s0) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(err) => {
                return CheckOutcome::Violated(
                    eval_err_to_violation(&err, 75, true, trace_init),
                    CheckStats {
                        duration_ms: duration_ms(&start),
                        ..CheckStats::default()
                    },
                );
            }
        }
        drop(init_trace_guard);
        init_states.push(s0);
    }

    if !resolved.is_assume_only && resolved.next_op.is_none() && resolved.next_expr.is_none() {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 75,
                message: "No next state actions defined to generate successor states from."
                    .to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                states_checked: raw_init_count,
                duration_ms: duration_ms(&start),
                ..CheckStats::default()
            },
        );
    }

    if init_states.is_empty() {
        let stats = CheckStats {
            states_checked: raw_init_count,
            duration_ms: duration_ms(&start),
            ..CheckStats::default()
        };
        return if let Some(violation) = check_postcondition(eval, ctx, &resolved, &stats) {
            CheckOutcome::Violated(violation, stats)
        } else {
            CheckOutcome::Success(stats)
        };
    }

    let num_workers = cfg.workers.max(1);
    let effective_seed = cfg.seed.wrapping_add(cfg.aril.cast_unsigned());
    let worker_rngs = &derive_worker_rngs(effective_seed, num_workers);
    let abort = AtomicBool::new(false);
    let total_checked = AtomicU64::new(0);
    let max_depth_seen = AtomicU64::new(0);
    let first_violation = std::sync::Mutex::new(None);
    let sim_file_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

    let run_worker = |worker_id: usize| {
        let _meta_guard = eistla_ir::TlcRunMetaGuard::push(run_meta.clone());
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        let _reg_guard = if num_workers > 1 {
            Some(crate::eval::TlcWorkerRegGuard::enter(
                std::collections::HashMap::new(),
            ))
        } else {
            None
        };
        let mut rng = worker_rngs[worker_id].clone();
        let mut local_checked: u64 = 0;

        for trace_idx in 0..traces_per_worker {
            if abort.load(Ordering::Relaxed) || ctx.tlc_exit_requested() {
                break;
            }
            let init_idx = rng.pick_index(init_states.len());
            let mut cur_state = init_states[init_idx].clone();
            local_checked += 1;

            let mut trace = vec![TraceState {
                action_label: "Initial predicate".to_owned(),
                state: cur_state.clone(),
            }];
            let mut action_counts: std::collections::HashMap<String, i64> =
                std::collections::HashMap::new();

            for step in 0..depth {
                if abort.load(Ordering::Relaxed) || ctx.tlc_exit_requested() {
                    break;
                }
                let lvl = i64::try_from(step + 1).unwrap_or(i64::MAX);
                let cur_diam = i64::try_from(
                    max_depth_seen
                        .load(Ordering::Relaxed)
                        .max(u64::try_from(step + 1).unwrap_or(u64::MAX)),
                )
                .unwrap_or(i64::MAX);
                let _step_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                    level: lvl,
                    diameter: cur_diam,
                    distinct: i64::try_from(local_checked).unwrap_or(i64::MAX),
                    queue: 0,
                    rng_state: Some(rng.next_u64()),
                });
                let cur_act_name = trace
                    .last()
                    .and_then(|ts| ts.action_label.split(" line ").next())
                    .unwrap_or("")
                    .to_owned();
                let incoming_action = eistla_ir::TlcActionInfo {
                    name: cur_act_name,
                    span: None,
                    context: None,
                };
                let pick_res = {
                    let sim_trace_prov = SimTraceProvider {
                        trace: &trace,
                        extra_child: None,
                        incoming: Some(incoming_action.clone()),
                        outgoing: None,
                        actions: &action_counts,
                    };
                    let _sim_trace = eistla_ir::TlcTraceGuard::push(&sim_trace_prov);
                    pick_random_next_states(
                        eval,
                        &hir,
                        ctx,
                        &resolved,
                        &checks,
                        &spec.module_names,
                        next_disjuncts.as_deref(),
                        fallback_disj_action.as_ref(),
                        &cur_state,
                        &trace,
                        Some(&incoming_action),
                        &action_counts,
                        &mut rng,
                        &mut local_checked,
                    )
                };
                let (mut transitions, any_raw_transition) = match pick_res {
                    Ok(ts) => ts,
                    Err(v) => {
                        record_violation(&first_violation, &abort, *v);
                        break;
                    }
                };

                if transitions.is_empty() {
                    if check_deadlock && !any_raw_transition && !ctx.tlc_exit_requested() {
                        match is_terminal_state(eval, ctx, resolved.terminal, &cur_state) {
                            Ok(true) => {}
                            Ok(false) => {
                                record_violation(
                                    &first_violation,
                                    &abort,
                                    Violation::Deadlock {
                                        trace: trace.clone(),
                                    },
                                );
                            }
                            Err(err) => {
                                record_violation(
                                    &first_violation,
                                    &abort,
                                    eval_err_to_violation(&err, 75, false, trace.clone()),
                                );
                            }
                        }
                    }
                    break;
                }

                let pick_idx = rng.pick_index(transitions.len());
                let chosen = transitions.swap_remove(pick_idx);
                if let Some(ref act_name) = chosen.action_name {
                    *action_counts.entry(act_name.clone()).or_insert(0) += 1;
                }
                let action_label = format_action_label(
                    chosen.action_name.as_deref(),
                    chosen.span,
                    &spec.module_names,
                );
                let next_state = chosen.state;
                trace.push(TraceState {
                    action_label,
                    state: next_state.clone(),
                });
                cur_state = next_state;
                let cur_d = u64::try_from(step + 1).unwrap_or(u64::MAX);
                max_depth_seen.fetch_max(cur_d, Ordering::Relaxed);
            }
            run_meta.completed_traces.fetch_add(1, Ordering::Relaxed);
            run_meta.record_actions(&action_counts);

            if let Some(ref prefix) = cfg.simulate_file
                && !abort.load(Ordering::Relaxed)
                && let Err(err_msg) =
                    write_simulate_trace_file(prefix, cfg, worker_id, trace_idx, &trace, spec, ctx)
            {
                let mut g = sim_file_err.lock().expect("sim_file_err mutex poisoned");
                if g.is_none() {
                    *g = Some(err_msg);
                }
                abort.store(true, Ordering::Release);
                break;
            }

            if !abort.load(Ordering::Relaxed) && !checks.liveness_exprs.is_empty() {
                match check_trace_liveness_exprs_with_assumptions(
                    eval,
                    ctx,
                    &resolved.fairness,
                    &resolved.quantified_fairness,
                    &resolved.temporal_assumptions,
                    &checks.liveness_exprs,
                    &trace,
                ) {
                    Ok(Some(violation)) => {
                        record_violation(&first_violation, &abort, violation);
                        break;
                    }
                    Ok(None) => {}
                    Err(err) => {
                        record_violation(
                            &first_violation,
                            &abort,
                            eval_err_to_violation(&err, 77, false, trace),
                        );
                        break;
                    }
                }
            }
        }

        total_checked.fetch_add(local_checked, Ordering::Relaxed);
    };

    if num_workers <= 1 {
        run_worker(0);
    } else {
        std::thread::scope(|s| {
            for wid in 0..num_workers {
                std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(s, move || run_worker(wid))
                    .expect("failed to spawn simulation worker thread");
            }
        });
    }

    let checked = total_checked.load(Ordering::Acquire);
    run_meta.states_generated.store(checked, Ordering::Relaxed);
    let stats = CheckStats {
        states_generated: checked,
        distinct_states: checked,
        queue_left: 0,
        max_depth: usize::try_from(max_depth_seen.load(Ordering::Relaxed)).unwrap_or(usize::MAX),
        states_checked: checked,
        duration_ms: duration_ms(&start),
        ..CheckStats::default()
    };

    if let Some(err_msg) = sim_file_err.into_inner().expect("mutex poisoned") {
        CheckOutcome::ConfigError(err_msg)
    } else if let Some(violation) = first_violation.into_inner().expect("mutex poisoned") {
        CheckOutcome::Violated(violation, stats)
    } else if let Some(violation) = check_postcondition(eval, ctx, &resolved, &stats) {
        CheckOutcome::Violated(violation, stats)
    } else {
        CheckOutcome::Success(stats)
    }
}

/// Writes a single simulated trace to `<prefix>_<worker_id>_<trace_idx>`.
///
/// # Errors
///
/// Returns an error message if creating or writing the file fails.
pub fn write_simulate_trace_file(
    prefix: &std::path::Path,
    cfg: &RunConfig,
    worker_id: usize,
    trace_idx: usize,
    trace: &[TraceState],
    spec: &eistla_ir::CompiledSpec,
    ctx: &dyn EvalContext,
) -> Result<(), String> {
    let base = if prefix.is_relative() {
        cfg.work_dir.join(prefix)
    } else {
        prefix.to_path_buf()
    };
    let out_path = std::path::PathBuf::from(format!("{}_{worker_id}_{trace_idx}", base.display()));
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create simulate output directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let mod_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("SimTrace");
    let intern = ctx.intern();
    let mut buf = String::new();
    let _ = writeln!(buf, "---------------- MODULE {mod_name} -----------------");
    for (idx, step) in trace.iter().enumerate() {
        let num = idx + 1;
        let _ = writeln!(buf, "STATE_{num} ==");
        if spec.vars.len() == 1 {
            let _ = writeln!(
                buf,
                "{} = {}",
                spec.vars[0].name,
                step.state.0[0].format_tla_with_terse(intern, cfg.terse)
            );
        } else {
            for (v_idx, var) in spec.vars.iter().enumerate() {
                let _ = writeln!(
                    buf,
                    "/\\ {} = {}",
                    var.name,
                    step.state.0[v_idx].format_tla_with_terse(intern, cfg.terse)
                );
            }
        }
        buf.push('\n');
    }
    let _ = writeln!(buf, "=================================================");
    let mut f = fs::File::create(&out_path)
        .map_err(|e| format!("Failed to write simulate trace {}: {e}", out_path.display()))?;
    f.write_all(buf.as_bytes())
        .map_err(|e| format!("Failed to write simulate trace {}: {e}", out_path.display()))
}

const SMALL_PRIMES: &[usize] = &[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn pick_coprime_stride(len: usize, rng: &mut Xoshiro256StarStar) -> usize {
    let mut candidates = [0usize; SMALL_PRIMES.len()];
    let mut count = 0usize;
    for &p in SMALL_PRIMES {
        if gcd(p, len) == 1 {
            candidates[count] = p;
            count += 1;
        }
    }
    if count == 0 {
        1
    } else {
        candidates[rng.pick_index(count)]
    }
}

/// Evaluates one simulation step and returns surviving filtered transitions plus
/// whether any raw transition was generated (for deadlock detection).
///
/// # Errors
///
/// Returns `Box<Violation>` if an invariant, action property, or constraint fails.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn pick_random_next_states<S: std::hash::BuildHasher>(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    module_names: &[String],
    next_disjuncts: Option<&[eistla_ir::HirExpr]>,
    fallback_disj_action: Option<&(String, eistla_ir::Span)>,
    state: &State,
    trace: &[TraceState],
    incoming_action: Option<&eistla_ir::TlcActionInfo>,
    action_counts: &std::collections::HashMap<String, i64, S>,
    rng: &mut Xoshiro256StarStar,
    local_checked: &mut u64,
) -> Result<(Vec<Transition>, bool), Box<Violation>> {
    let map_gen_err = |err: &eistla_ir::EvalError| {
        Box::new(eval_err_to_violation(err, 255, false, trace.to_vec()))
    };

    let mut any_raw = false;
    if let Some(disjuncts) = next_disjuncts
        && disjuncts.len() > 1
    {
        let len = disjuncts.len();
        let start = rng.pick_index(len);
        let stride = pick_coprime_stride(len, rng);
        for k in 0..len {
            let idx = (start + k * stride) % len;
            let mut raw = Vec::new();
            let mut violation: Option<Violation> = None;
            let mut exit_suppressed = false;
            let gen_res =
                hir.generate_next_expr_with(ctx, &disjuncts[idx], state, &mut |mut tr| {
                    if tr.action_name.is_none()
                        && let Some((name, sp)) = fallback_disj_action
                    {
                        tr.action_name = Some(name.clone());
                        if tr.span.is_none() {
                            tr.span = Some(*sp);
                        }
                    }
                    any_raw = true;
                    *local_checked += 1;
                    if let Some(v) = check_sim_transition(
                        eval,
                        ctx,
                        checks,
                        module_names,
                        state,
                        &tr,
                        trace,
                        incoming_action,
                        action_counts,
                    ) {
                        if ctx.tlc_exit_requested() {
                            exit_suppressed = true;
                        } else {
                            violation = Some(v);
                        }
                        return Ok(false);
                    }
                    raw.push(tr);
                    Ok(true)
                });
            if let Some(v) = violation {
                return Err(Box::new(v));
            }
            if exit_suppressed {
                return Ok((Vec::new(), true));
            }
            if let Err(err) = gen_res {
                if ctx.tlc_exit_requested() {
                    return Ok((Vec::new(), true));
                }
                return Err(map_gen_err(&err));
            }
            let kept = filter_sim_transitions(
                eval,
                ctx,
                resolved,
                module_names,
                state,
                raw,
                trace,
                incoming_action,
                action_counts,
            )?;
            if ctx.tlc_exit_requested() && kept.is_empty() {
                return Ok((Vec::new(), any_raw));
            }
            if !kept.is_empty() {
                return Ok((kept, true));
            }
        }
        return Ok((Vec::new(), any_raw));
    }

    let mut raw = Vec::new();
    let mut violation: Option<Violation> = None;
    let mut exit_suppressed = false;
    let gen_res = generate_next_dispatch_with(eval, ctx, resolved, state, &mut |tr| {
        any_raw = true;
        *local_checked += 1;
        if let Some(v) = check_sim_transition(
            eval,
            ctx,
            checks,
            module_names,
            state,
            &tr,
            trace,
            incoming_action,
            action_counts,
        ) {
            if ctx.tlc_exit_requested() {
                exit_suppressed = true;
            } else {
                violation = Some(v);
            }
            return Ok(false);
        }
        raw.push(tr);
        Ok(true)
    });
    if let Some(v) = violation {
        return Err(Box::new(v));
    }
    if exit_suppressed {
        return Ok((Vec::new(), true));
    }
    if let Err(err) = gen_res {
        if ctx.tlc_exit_requested() {
            return Ok((Vec::new(), true));
        }
        return Err(map_gen_err(&err));
    }
    let kept = filter_sim_transitions(
        eval,
        ctx,
        resolved,
        module_names,
        state,
        raw,
        trace,
        incoming_action,
        action_counts,
    )?;
    Ok((kept, any_raw))
}

#[allow(clippy::too_many_arguments)]
fn filter_sim_transitions<S: std::hash::BuildHasher>(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    module_names: &[String],
    cur_state: &State,
    transitions: Vec<Transition>,
    trace: &[TraceState],
    incoming_action: Option<&eistla_ir::TlcActionInfo>,
    action_counts: &std::collections::HashMap<String, i64, S>,
) -> Result<Vec<Transition>, Box<Violation>> {
    if resolved.action_constraints.is_empty()
        && resolved.constraints.is_empty()
        && resolved.type_constraint.is_none()
    {
        return Ok(transitions);
    }
    let mut kept = Vec::with_capacity(transitions.len());
    for tr in transitions {
        let tr_action = eistla_ir::TlcActionInfo {
            name: tr.action_name.clone().unwrap_or_default(),
            span: tr.span,
            context: None,
        };
        let tr_label = || format_action_label(tr.action_name.as_deref(), tr.span, module_names);
        if !resolved.action_constraints.is_empty() {
            let act_prov = SimTraceProvider {
                trace,
                extra_child: None,
                incoming: incoming_action.cloned(),
                outgoing: Some(tr_action.clone()),
                actions: action_counts,
            };
            let _act_guard = eistla_ir::TlcTraceGuard::push(&act_prov);
            match eval_action_constraints(
                eval,
                ctx,
                &resolved.action_constraints,
                cur_state,
                &tr.state,
            ) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(err) => {
                    if ctx.tlc_exit_requested() {
                        return Ok(Vec::new());
                    }
                    let mut err_trace = Vec::with_capacity(trace.len() + 1);
                    err_trace.extend(trace.iter().cloned());
                    err_trace.push(TraceState {
                        action_label: tr_label(),
                        state: tr.state,
                    });
                    let code = constraint_err_code(&err);
                    return Err(Box::new(eval_err_to_violation(
                        &err, code, false, err_trace,
                    )));
                }
            }
        }
        if resolved.constraints.is_empty() && resolved.type_constraint.is_none() {
            kept.push(tr);
        } else {
            let child_lbl = tr_label();
            let c_res = {
                let state_prov = SimTraceProvider {
                    trace,
                    extra_child: Some((child_lbl.clone(), &tr.state)),
                    incoming: Some(tr_action),
                    outgoing: None,
                    actions: action_counts,
                };
                let _state_guard = eistla_ir::TlcTraceGuard::push(&state_prov);
                eval_all_state_constraints(eval, ctx, resolved, &tr.state)
            };
            match c_res {
                Ok(true) => kept.push(tr),
                Ok(false) => {}
                Err(err) => {
                    if ctx.tlc_exit_requested() {
                        return Ok(Vec::new());
                    }
                    let mut err_trace = Vec::with_capacity(trace.len() + 1);
                    err_trace.extend(trace.iter().cloned());
                    err_trace.push(TraceState {
                        action_label: child_lbl,
                        state: tr.state,
                    });
                    let code = constraint_err_code(&err);
                    return Err(Box::new(eval_err_to_violation(
                        &err, code, false, err_trace,
                    )));
                }
            }
        }
    }
    Ok(kept)
}

#[allow(clippy::too_many_arguments)]
fn check_sim_transition<S: std::hash::BuildHasher>(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    module_names: &[String],
    cur_state: &State,
    tr: &Transition,
    trace: &[TraceState],
    incoming_action: Option<&eistla_ir::TlcActionInfo>,
    action_counts: &std::collections::HashMap<String, i64, S>,
) -> Option<Violation> {
    let tr_label = format_action_label(tr.action_name.as_deref(), tr.span, module_names);
    let make_tr_trace = || {
        let mut full = Vec::with_capacity(trace.len() + 1);
        full.extend(trace.iter().cloned());
        full.push(TraceState {
            action_label: tr_label.clone(),
            state: tr.state.clone(),
        });
        full
    };
    let tr_action = eistla_ir::TlcActionInfo {
        name: tr.action_name.clone().unwrap_or_default(),
        span: tr.span,
        context: None,
    };

    if !checks.action_props.is_empty() {
        let act_prov = SimTraceProvider {
            trace,
            extra_child: None,
            incoming: incoming_action.cloned(),
            outgoing: Some(tr_action.clone()),
            actions: action_counts,
        };
        let _act_guard = eistla_ir::TlcTraceGuard::push(&act_prov);
        for prop in &checks.action_props {
            match eval_box_action_check(eval, ctx, prop, cur_state, &tr.state) {
                Ok(true) => {}
                Ok(false) => {
                    return Some(Violation::ActionProperty {
                        label: prop.display_label.clone(),
                        span: prop.span,
                        in_init: false,
                        trace: make_tr_trace(),
                    });
                }
                Err(err) => {
                    return Some(eval_err_to_violation(&err, 13, false, make_tr_trace()));
                }
            }
        }
    }

    let child_prov = SimTraceProvider {
        trace,
        extra_child: Some((tr_label.clone(), &tr.state)),
        incoming: Some(tr_action),
        outgoing: None,
        actions: action_counts,
    };
    let _child_guard = eistla_ir::TlcTraceGuard::push(&child_prov);
    check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, make_tr_trace)
}

fn record_violation(
    slot: &std::sync::Mutex<Option<Violation>>,
    abort: &AtomicBool,
    violation: Violation,
) {
    let mut guard = slot.lock().expect("violation mutex poisoned");
    if guard.is_none() {
        *guard = Some(violation);
    }
    abort.store(true, Ordering::Release);
}

fn duration_ms(start: &Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
