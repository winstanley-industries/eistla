//! Deterministic parallel random-walk simulation engine (`-simulate`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use eistla_ir::{
    CheckOutcome, CheckStats, EvalContext, EvalErrorKind, PropertyChecks, RunConfig, RunMode,
    SpecEvaluator, State, TraceState, Transition, Violation, classify_cfg_checks,
    eval_box_action_check,
};

use crate::bfs::{
    check_constant_checks, check_postcondition, check_state_invariants,
    check_state_invariants_lazy, constraint_err_code, eval_action_constraints, eval_bool_hir,
    eval_constraints, eval_err_to_violation, format_action_label,
};
use crate::eval::{
    HirEvaluator, ResolvedSpec, check_assumptions, generate_init_dispatch, generate_next_dispatch,
    resolve_spec_directives,
};
use crate::liveness::check_trace_liveness_exprs_with_quantified;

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
pub(crate) struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    pub(crate) const fn from_seed(seed: u64) -> Self {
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

    pub(crate) const fn next_u64(&mut self) -> u64 {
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

    pub(crate) const fn jump(&mut self) {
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

    fn pick_index(&mut self, len: usize) -> usize {
        if len <= 1 {
            return 0;
        }
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        usize::try_from((u128::from(self.next_u64()) * u128::from(len_u64)) >> 64).unwrap_or(0)
    }
}

pub(crate) fn derive_worker_rngs(master_seed: u64, num_workers: usize) -> Vec<Xoshiro256StarStar> {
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

    let raw_inits = match generate_init_dispatch(eval, ctx, &resolved) {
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
        let trace_init = vec![TraceState {
            action_label: "Initial predicate".to_owned(),
            state: s0.clone(),
        }];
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
        match eval_constraints(eval, ctx, &resolved.constraints, &s0) {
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
        init_states.push(s0);
    }

    if init_states.is_empty() {
        let stats = CheckStats {
            states_checked: raw_init_count,
            duration_ms: duration_ms(&start),
            ..CheckStats::default()
        };
        return if let Some(violation) = check_postcondition(eval, ctx, &resolved) {
            CheckOutcome::Violated(violation, stats)
        } else {
            CheckOutcome::Success(stats)
        };
    }

    let num_workers = cfg.workers.max(1);
    let worker_rngs = &derive_worker_rngs(cfg.seed, num_workers);
    let abort = AtomicBool::new(false);
    let total_checked = AtomicU64::new(0);
    let max_depth_seen = AtomicU64::new(0);
    let first_violation = std::sync::Mutex::new(None);

    let run_worker = |worker_id: usize| {
        let mut rng = worker_rngs[worker_id].clone();
        let mut local_checked: u64 = 0;

        for _ in 0..traces_per_worker {
            if abort.load(Ordering::Relaxed) {
                break;
            }
            let init_idx = rng.pick_index(init_states.len());
            let mut cur_state = init_states[init_idx].clone();
            local_checked += 1;

            let mut trace = vec![TraceState {
                action_label: "Initial predicate".to_owned(),
                state: cur_state.clone(),
            }];

            for step in 0..depth {
                if abort.load(Ordering::Relaxed) {
                    break;
                }
                let (mut transitions, any_raw_transition) = match pick_random_next_states(
                    eval,
                    &hir,
                    ctx,
                    &resolved,
                    &checks,
                    &spec.module_names,
                    next_disjuncts.as_deref(),
                    &cur_state,
                    &trace,
                    &mut rng,
                    &mut local_checked,
                ) {
                    Ok(ts) => ts,
                    Err(v) => {
                        record_violation(&first_violation, &abort, *v);
                        break;
                    }
                };

                if transitions.is_empty() {
                    if check_deadlock && !any_raw_transition {
                        record_violation(
                            &first_violation,
                            &abort,
                            Violation::Deadlock {
                                trace: trace.clone(),
                            },
                        );
                    }
                    break;
                }

                let pick_idx = rng.pick_index(transitions.len());
                let chosen = transitions.swap_remove(pick_idx);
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

            if !abort.load(Ordering::Relaxed) && !checks.liveness_exprs.is_empty() {
                match check_trace_liveness_exprs_with_quantified(
                    eval,
                    ctx,
                    &resolved.fairness,
                    &resolved.quantified_fairness,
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
                s.spawn(move || run_worker(wid));
            }
        });
    }

    let checked = total_checked.load(Ordering::Acquire);
    let stats = CheckStats {
        states_generated: checked,
        distinct_states: checked,
        queue_left: 0,
        max_depth: usize::try_from(max_depth_seen.load(Ordering::Relaxed)).unwrap_or(usize::MAX),
        states_checked: checked,
        duration_ms: duration_ms(&start),
    };

    if let Some(violation) = first_violation.into_inner().expect("mutex poisoned") {
        CheckOutcome::Violated(violation, stats)
    } else if let Some(violation) = check_postcondition(eval, ctx, &resolved) {
        CheckOutcome::Violated(violation, stats)
    } else {
        CheckOutcome::Success(stats)
    }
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

#[allow(clippy::too_many_arguments)]
fn pick_random_next_states(
    eval: &dyn SpecEvaluator,
    hir: &HirEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    module_names: &[String],
    next_disjuncts: Option<&[eistla_ir::HirExpr]>,
    state: &State,
    trace: &[TraceState],
    rng: &mut Xoshiro256StarStar,
    local_checked: &mut u64,
) -> Result<(Vec<Transition>, bool), Box<Violation>> {
    let map_gen_err = |err: &eistla_ir::EvalError| {
        let code = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
            14
        } else {
            75
        };
        Box::new(eval_err_to_violation(err, code, false, trace.to_vec()))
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
            let raw = hir
                .generate_next_expr(ctx, &disjuncts[idx], state)
                .map_err(|err| map_gen_err(&err))?;
            if !raw.is_empty() {
                any_raw = true;
            }
            if let Some(violation) = check_sim_siblings(
                eval,
                ctx,
                checks,
                module_names,
                state,
                &raw,
                trace,
                local_checked,
            ) {
                return Err(Box::new(violation));
            }
            let kept =
                filter_sim_transitions(eval, ctx, resolved, module_names, state, raw, trace)?;
            if !kept.is_empty() {
                return Ok((kept, true));
            }
        }
        return Ok((Vec::new(), any_raw));
    }
    let raw =
        generate_next_dispatch(eval, ctx, resolved, state).map_err(|err| map_gen_err(&err))?;
    any_raw = !raw.is_empty();
    if let Some(violation) = check_sim_siblings(
        eval,
        ctx,
        checks,
        module_names,
        state,
        &raw,
        trace,
        local_checked,
    ) {
        return Err(Box::new(violation));
    }
    let kept = filter_sim_transitions(eval, ctx, resolved, module_names, state, raw, trace)?;
    Ok((kept, any_raw))
}

fn filter_sim_transitions(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    module_names: &[String],
    cur_state: &State,
    transitions: Vec<Transition>,
    trace: &[TraceState],
) -> Result<Vec<Transition>, Box<Violation>> {
    if resolved.action_constraints.is_empty() && resolved.constraints.is_empty() {
        return Ok(transitions);
    }
    let mut kept = Vec::with_capacity(transitions.len());
    for tr in transitions {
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
                let mut err_trace = Vec::with_capacity(trace.len() + 1);
                err_trace.extend(trace.iter().cloned());
                err_trace.push(TraceState {
                    action_label: format_action_label(
                        tr.action_name.as_deref(),
                        tr.span,
                        module_names,
                    ),
                    state: tr.state,
                });
                let code = constraint_err_code(&err);
                return Err(Box::new(eval_err_to_violation(
                    &err, code, false, err_trace,
                )));
            }
        }
        match eval_constraints(eval, ctx, &resolved.constraints, &tr.state) {
            Ok(true) => kept.push(tr),
            Ok(false) => {}
            Err(err) => {
                let mut err_trace = Vec::with_capacity(trace.len() + 1);
                err_trace.extend(trace.iter().cloned());
                err_trace.push(TraceState {
                    action_label: format_action_label(
                        tr.action_name.as_deref(),
                        tr.span,
                        module_names,
                    ),
                    state: tr.state,
                });
                let code = constraint_err_code(&err);
                return Err(Box::new(eval_err_to_violation(
                    &err, code, false, err_trace,
                )));
            }
        }
    }
    Ok(kept)
}

#[allow(clippy::too_many_arguments)]
fn check_sim_siblings(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    module_names: &[String],
    cur_state: &State,
    transitions: &[Transition],
    trace: &[TraceState],
    local_checked: &mut u64,
) -> Option<Violation> {
    for tr in transitions {
        *local_checked += 1;
        let make_tr_trace = || {
            let mut full = Vec::with_capacity(trace.len() + 1);
            full.extend(trace.iter().cloned());
            full.push(TraceState {
                action_label: format_action_label(tr.action_name.as_deref(), tr.span, module_names),
                state: tr.state.clone(),
            });
            full
        };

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
                    let code = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                        14
                    } else {
                        77
                    };
                    return Some(eval_err_to_violation(&err, code, false, make_tr_trace()));
                }
            }
        }

        if let Some(violation) =
            check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, make_tr_trace)
        {
            return Some(violation);
        }
    }
    None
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
