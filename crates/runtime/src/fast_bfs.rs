//! Arena-allocated, ping-pong parallel BFS model checker using [`AVal`],
//! incremental 128-bit fingerprinting, invariant skipping, and 8-byte trace replay.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::Instant;

use eistla_ir::{
    AVal, ActionPropCheck, Bump, CheckOutcome, CheckStats, CompiledSpec, EvalContext, EvalError,
    EvalErrorKind, EvalResult, FrozenArena, HirExpr, OpBody, OpId, OpLevel, RunConfig, Span,
    SpecEvaluator, State, TraceState, Violation, classify_cfg_checks, fingerprint128_aval_nosym,
    fingerprint128_state_from_vars, plain_var_contrib,
};

use crate::bfs::{
    check_constant_checks, check_postcondition, constraint_err_code, eval_err_to_violation,
    format_action_label, run_bfs,
};
use crate::eval::{
    HirEvaluator, ResolvedSpec, RuntimeContext, check_assumptions, compute_op_action_primed_vars,
    compute_op_read_vars, compute_side_effect_ops, expr_action_primed_vars_mask,
    expr_action_stutter_dep_vars_mask, expr_all_read_vars_mask, expr_has_side_effect,
    expr_is_provably_reflexive_on_stutter, expr_read_vars_mask, resolve_spec_directives,
    spec_uses_random_element,
};
use crate::fast_ctx::{
    CROSS_MEMO_MAX_ARENA_BYTES, CrossMemo0Table, CrossMemoArena, FastEvalCtx, FastSpecEvaluator,
    Memo0Dep, StateCache, StateCacheStorage,
};
use crate::fpset::FpSet128;
use crate::symmetry::SymParentCache;

#[derive(Clone, Copy, PartialEq, Eq)]
enum IncrFpMode {
    None,
    Plain,
    Sym,
}

#[derive(Clone, Copy)]
struct TraceEntry {
    parent_id: u32,
    tr_ord: u32,
}

pub(crate) struct FastInvCheck {
    pub(crate) name: String,
    pub(crate) op: OpId,
    pub(crate) read_vars: u128,
    pub(crate) skippable: bool,
    pub(crate) conjunct_masks: Vec<(bool, u128)>,
}

pub(crate) struct FastBoxInvCheck {
    name: String,
    expr: HirExpr,
    span: Span,
    read_vars: u128,
    skippable: bool,
    compiled_target: Option<(OpId, u16)>,
}

struct FastActionProp {
    prop: ActionPropCheck,
    vars_mask: Option<u128>,
    action_primed_vars: u128,
    action_stutter_vars: u128,
    action_skippable: bool,
    statically_reflexive: bool,
}

const PLAIN_FP_SEED: u128 = 0x517c_c1b7_2722_0a95_9e37_79b9_7f4a_7c15;

#[inline]
#[must_use]
pub(crate) fn plain_state_fp_from_var_fps(var_fps: &[u128]) -> u128 {
    let mut fp = PLAIN_FP_SEED;
    for (i, &vfp) in var_fps.iter().enumerate() {
        fp ^= plain_var_contrib(i, vfp);
    }
    fp
}

struct FastChecks {
    invs: Vec<FastInvCheck>,
    box_invs: Vec<FastBoxInvCheck>,
    init_checks: Vec<(String, HirExpr, Span)>,
    action_props: Vec<FastActionProp>,
}

struct LevelChunk {
    states: Vec<(u64, u64)>,
    var_fps: Vec<u128>,
    state_fps: Vec<u128>,
    var_fp_perms: Vec<u32>,
    stutter_ok_bits: Vec<u64>,
    num_states: usize,
}

impl LevelChunk {
    fn cleared(mut self) -> Self {
        self.states.clear();
        self.var_fps.clear();
        self.state_fps.clear();
        self.var_fp_perms.clear();
        self.stutter_ok_bits.clear();
        self.num_states = 0;
        self
    }
}

struct LevelState {
    arenas: Vec<FrozenArena>,
    chunks: Vec<LevelChunk>,
    chunk_ends: Vec<usize>,
    base_trace_id: u32,
    total_states: usize,
}

impl LevelState {
    const fn num_states(&self) -> usize {
        self.total_states
    }
}

struct WorkerOut {
    frozen_arena: Option<FrozenArena>,
    next_states: Vec<(u64, u64)>,
    next_var_fps: Vec<u128>,
    next_state_fps: Vec<u128>,
    next_var_fp_perms: Vec<u32>,
    next_stutter_ok_bits: Vec<u64>,
    next_traces: Vec<TraceEntry>,
    generated: u64,
    violation: Option<Violation>,
}

struct WorkerL2 {
    enabled: bool,
    arena: CrossMemoArena,
    parent: CrossMemo0Table,
    child: CrossMemo0Table,
}

impl WorkerL2 {
    fn new(slot_deps: &[(bool, u128)], enabled: bool) -> Self {
        let deps = if enabled {
            slot_deps.to_vec()
        } else {
            Vec::new()
        };
        Self {
            enabled,
            arena: CrossMemoArena::new(),
            parent: CrossMemo0Table::new(deps.clone()),
            child: CrossMemo0Table::new(deps),
        }
    }

    #[inline]
    fn begin_parent(&mut self) {
        if self.enabled && self.arena.maybe_reset(CROSS_MEMO_MAX_ARENA_BYTES) {
            self.parent.clear();
            self.child.clear();
        }
    }
}

struct GateState {
    phase: u64,
    arrived: usize,
    participants: usize,
    aborted: bool,
}

struct LevelGate {
    state: Mutex<GateState>,
    cv: Condvar,
}

impl LevelGate {
    fn new(participants: usize) -> Self {
        Self {
            state: Mutex::new(GateState {
                phase: 0,
                arrived: 0,
                participants,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn set_participants(&self, participants: usize) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.participants = participants;
        if g.participants > 0 && g.arrived >= g.participants {
            g.phase += 1;
            g.arrived = 0;
            self.cv.notify_all();
        }
    }

    fn wait(&self) -> bool {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.aborted {
            return false;
        }
        let my_phase = g.phase;
        g.arrived += 1;
        if g.arrived >= g.participants {
            g.phase += 1;
            g.arrived = 0;
            self.cv.notify_all();
            return true;
        }
        while !g.aborted && g.phase == my_phase {
            g = self
                .cv
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        !g.aborted
    }

    fn abort(&self) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.aborted = true;
        self.cv.notify_all();
    }
}

struct SharedBfs<'a> {
    fast: &'a dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'a>,
    resolved: &'a ResolvedSpec,
    checks: &'a FastChecks,
    fpset: &'a FpSet128,
    check_deadlock: bool,
    fp_mode: IncrFpMode,
    num_vars: usize,
    module_names: &'a [String],
    memo0_slot_deps: &'a [(bool, u128)],
    l2_enabled: bool,
    gate_start: LevelGate,
    gate_end: LevelGate,
    cursor: AtomicUsize,
    abort: AtomicBool,
    done: AtomicBool,
    level: RwLock<Option<LevelState>>,
    trace_table: RwLock<Vec<TraceEntry>>,
    slots: Vec<Mutex<WorkerOut>>,
}

/// Executes single-node parallel BFS using zero-`Drop` [`AVal`]s, ping-pong
/// arenas, per-state memoization, invariant dependency skipping, and 8-byte
/// counterexample trace replay.
///
/// Automatically falls back to [`run_bfs`] for temporal/liveness checks or specs
/// calling `RandomElement`.
///
/// # Panics
///
/// Panics if more than `u32::MAX` states are tracked in the trace table or an
/// internal synchronization primitive is poisoned.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_fast_bfs(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    runtime: &RuntimeContext,
    cfg: &RunConfig,
) -> CheckOutcome {
    let start = Instant::now();
    let spec = eval.spec();
    let resolve_op = |op| runtime.resolve_op(op);

    let resolved = match resolve_spec_directives(spec, runtime.cfg(), &resolve_op) {
        Ok(r) => r,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };
    let raw_checks = match classify_cfg_checks(spec, runtime.cfg(), &resolve_op) {
        Ok(c) => c,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };

    if let Some(outcome) = check_constant_checks(eval, runtime, &raw_checks, &start) {
        return outcome;
    }

    if !raw_checks.liveness.is_empty() || spec_uses_random_element(spec, runtime.op_overrides()) {
        return run_bfs(eval, runtime, cfg);
    }

    if let Some(violation) = check_assumptions(eval, runtime) {
        return CheckOutcome::Violated(
            violation,
            CheckStats {
                duration_ms: duration_ms(&start),
                ..CheckStats::default()
            },
        );
    }

    let fast_ctx = match FastEvalCtx::new(runtime, fast.static_shapes()) {
        Ok(c) => c,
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

    let side_effects = compute_side_effect_ops(spec, runtime.op_overrides());
    let op_read_vars = compute_op_read_vars(spec, runtime.op_overrides(), &side_effects);
    let (op_all_read, op_primed_read) =
        compute_op_action_primed_vars(spec, runtime.op_overrides(), &side_effects);
    let invs = build_fast_inv_checks_with_spec(
        spec,
        runtime.op_overrides(),
        &side_effects,
        &op_read_vars,
        &raw_checks.invariants,
    );
    let box_invs = raw_checks
        .box_invariants
        .into_iter()
        .enumerate()
        .map(|(i, (name, expr, span))| {
            let (unskippable, read_vars) = expr_read_vars_mask(
                runtime.op_overrides(),
                &side_effects,
                &op_read_vars,
                spec.vars.len(),
                &expr,
            );
            let compiled_target = raw_checks.box_invariant_targets.get(i).copied().flatten();
            FastBoxInvCheck {
                name,
                expr,
                span,
                read_vars,
                skippable: !unskippable,
                compiled_target,
            }
        })
        .collect();
    let action_props = raw_checks
        .action_props
        .into_iter()
        .map(|prop| {
            let vars_mask = extract_vars_mask(spec, runtime.op_overrides(), &prop.vars, 0);
            let action_has_side_effect =
                expr_has_side_effect(&side_effects, runtime.op_overrides(), &prop.action);
            let (action_unskippable, action_primed_vars) = expr_action_primed_vars_mask(
                runtime.op_overrides(),
                &side_effects,
                &op_all_read,
                &op_primed_read,
                spec.vars.len(),
                &prop.action,
            );
            let (all_unskippable, action_all_vars) = expr_all_read_vars_mask(
                runtime.op_overrides(),
                &side_effects,
                &op_all_read,
                spec.vars.len(),
                &prop.action,
            );
            let (stutter_unskippable, stutter_vars) = expr_action_stutter_dep_vars_mask(
                spec,
                runtime.op_overrides(),
                &side_effects,
                &op_all_read,
                &prop.action,
            );
            let action_stutter_vars = if stutter_unskippable {
                action_all_vars
            } else {
                stutter_vars
            };
            let statically_reflexive = !action_has_side_effect
                && expr_is_provably_reflexive_on_stutter(
                    spec,
                    runtime.op_overrides(),
                    &prop.action,
                );
            FastActionProp {
                prop,
                vars_mask,
                action_primed_vars,
                action_stutter_vars,
                action_skippable: !action_has_side_effect
                    && !action_unskippable
                    && !all_unskippable,
                statically_reflexive,
            }
        })
        .collect();
    let checks = FastChecks {
        invs,
        box_invs,
        init_checks: raw_checks.init_checks,
        action_props,
    };

    let check_deadlock = cfg.check_deadlock && runtime.cfg().check_deadlock.unwrap_or(true);
    let num_vars = spec.vars.len();
    let fp_mode = if resolved.view.is_some() {
        IncrFpMode::None
    } else if fast_ctx.symmetry_group().is_some_and(|g| !g.is_trivial()) {
        if num_vars <= 64 {
            IncrFpMode::Sym
        } else {
            IncrFpMode::None
        }
    } else if num_vars <= 128 {
        IncrFpMode::Plain
    } else {
        IncrFpMode::None
    };
    let top_inv_ops_list: Vec<OpId> = checks
        .invs
        .iter()
        .map(|inv| inv.op)
        .chain(
            checks
                .box_invs
                .iter()
                .filter_map(|binv| binv.compiled_target.map(|(op, _)| op)),
        )
        .collect();
    let memo0_slot_deps = compute_memo0_slot_deps(
        runtime,
        &top_inv_ops_list,
        fast.memo0_slot_deps(),
        &side_effects,
        &op_read_vars,
    );
    let l2_enabled = fp_mode != IncrFpMode::None && memo0_slot_deps.iter().any(|&(ok, _)| ok);
    let fpset = FpSet128::new();

    let (init_level, init_traces, mut states_generated) = match collect_initial_states_fast(
        fast, &fast_ctx, &resolved, &checks, &fpset, fp_mode, num_vars, &start,
    ) {
        Ok(res) => res,
        Err(outcome) => return *outcome,
    };

    let num_workers = cfg.workers.max(1);

    let max_depth = if init_level.num_states() == 0 {
        0usize
    } else if num_workers <= 1 {
        let mut trace_table = init_traces;
        match run_bfs_sequential(
            fast,
            &fast_ctx,
            &resolved,
            &checks,
            &fpset,
            check_deadlock,
            fp_mode,
            num_vars,
            &memo0_slot_deps,
            l2_enabled,
            init_level,
            &mut trace_table,
            &mut states_generated,
            &start,
        ) {
            Ok(d) => d,
            Err(o) => return *o,
        }
    } else {
        match run_bfs_parallel(
            fast,
            &fast_ctx,
            &resolved,
            &checks,
            &fpset,
            check_deadlock,
            fp_mode,
            num_vars,
            num_workers,
            &memo0_slot_deps,
            l2_enabled,
            init_level,
            init_traces,
            &mut states_generated,
            &start,
        ) {
            Ok(d) => d,
            Err(o) => return *o,
        }
    };

    let distinct = fpset.len();
    let final_stats = CheckStats {
        states_generated,
        distinct_states: distinct,
        queue_left: 0,
        max_depth,
        states_checked: distinct,
        duration_ms: duration_ms(&start),
    };

    if let Some(violation) = check_postcondition(eval, runtime, &resolved) {
        return CheckOutcome::Violated(violation, final_stats);
    }

    CheckOutcome::Success(final_stats)
}

/// Computes `skippable` and `read_vars` bitmasks for top-level invariants (exposed for tests).
#[cfg(test)]
#[must_use]
pub(crate) fn build_fast_inv_checks(
    invariants: &[(String, OpId)],
    op_read_vars: &[(bool, u128)],
) -> Vec<FastInvCheck> {
    invariants
        .iter()
        .map(|(name, op)| {
            let (unskippable, read_vars) = op_read_vars
                .get(usize::from(op.0))
                .copied()
                .unwrap_or((true, 0));
            FastInvCheck {
                name: name.clone(),
                op: *op,
                read_vars,
                skippable: !unskippable,
                conjunct_masks: Vec::new(),
            }
        })
        .collect()
}

/// Computes top-level and per-conjunct invariant dependency masks from `spec`.
#[must_use]
pub(crate) fn build_fast_inv_checks_with_spec(
    spec: &CompiledSpec,
    overrides: &[OpId],
    side_effects: &[bool],
    op_read_vars: &[(bool, u128)],
    invariants: &[(String, OpId)],
) -> Vec<FastInvCheck> {
    invariants
        .iter()
        .map(|(name, op)| {
            let (unskippable, read_vars) = op_read_vars
                .get(usize::from(op.0))
                .copied()
                .unwrap_or((true, 0));
            let resolved = overrides[usize::from(op.0)];
            let def = spec.op(resolved);
            let conjunct_masks = if def.params.is_empty()
                && def.level == OpLevel::State
                && !def.is_recursive
                && let OpBody::Expr(HirExpr::And(items, _)) = &def.body
                && (2..=64).contains(&items.len())
            {
                items
                    .iter()
                    .map(|item| {
                        let (cu, cm) = expr_read_vars_mask(
                            overrides,
                            side_effects,
                            op_read_vars,
                            spec.vars.len(),
                            item,
                        );
                        (!cu, cm)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            FastInvCheck {
                name: name.clone(),
                op: *op,
                read_vars,
                skippable: !unskippable,
                conjunct_masks,
            }
        })
        .collect()
}

fn extract_vars_mask(
    spec: &eistla_ir::CompiledSpec,
    overrides: &[OpId],
    expr: &HirExpr,
    depth: usize,
) -> Option<u128> {
    if depth > 64 {
        return None;
    }
    match expr {
        HirExpr::OpCall { op, args, .. } if args.is_empty() => {
            let resolved = overrides[usize::from(op.0)];
            if let OpBody::Expr(inner) = &spec.op(resolved).body {
                extract_vars_mask(spec, overrides, inner, depth + 1)
            } else {
                None
            }
        }
        HirExpr::StateVar { var, .. } => {
            let bit = u32::from(var.0);
            if bit < 128 { Some(1u128 << bit) } else { None }
        }
        HirExpr::Tuple(items, _) => {
            let mut mask = 0u128;
            for it in items {
                mask |= extract_vars_mask(spec, overrides, it, depth + 1)?;
            }
            Some(mask)
        }
        _ => None,
    }
}

fn compute_action_stutter_masks(action_props: &[FastActionProp]) -> (bool, u64, u64, u128, bool) {
    let use_stutter_bits = !action_props.is_empty() && action_props.len() <= 64;
    let mut static_reflexive_bits = 0u64;
    let mut all_props_primed_union = 0u128;
    let mut all_props_skippable = use_stutter_bits;
    for (pi, prop) in action_props.iter().enumerate() {
        if pi < 64 && prop.statically_reflexive {
            static_reflexive_bits |= 1u64 << pi;
        }
        all_props_primed_union |= prop.action_primed_vars;
        all_props_skippable &= prop.action_skippable;
    }
    let all_props_stutter_mask = if !use_stutter_bits {
        0
    } else if action_props.len() == 64 {
        u64::MAX
    } else {
        (1u64 << action_props.len()) - 1
    };
    (
        use_stutter_bits,
        static_reflexive_bits,
        all_props_stutter_mask,
        all_props_primed_union,
        all_props_skippable,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn collect_initial_states_fast(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    checks: &FastChecks,
    fpset: &FpSet128,
    fp_mode: IncrFpMode,
    num_vars: usize,
    start: &Instant,
) -> Result<(LevelState, Vec<TraceEntry>, u64), Box<CheckOutcome>> {
    let init_bump = Bump::new();
    let keep_bump = Bump::new();
    let mut states = Vec::new();
    let mut var_fps = Vec::new();
    let mut state_fps = Vec::new();
    let mut var_fp_perms = Vec::new();
    let mut stutter_ok_bits = Vec::new();
    let (use_stutter_bits, static_reflexive_bits, _, _, _) =
        compute_action_stutter_masks(&checks.action_props);
    let mut trace_table = Vec::new();
    let mut states_generated = 0u64;
    let mut cache_storage = StateCacheStorage::new(
        fast.memo_counts().0,
        fast.memo_counts().1,
        fast.memo_counts().2,
    );
    let mut sym_cache = SymParentCache::new();
    let mut early_outcome: Option<Box<CheckOutcome>> = None;
    let mut init_ord: u32 = 0;

    let mut process_init = |s0: &[AVal<'_>]| -> EvalResult<bool> {
        let cur_ord = init_ord;
        init_ord = init_ord
            .checked_add(1)
            .expect("initial state ordinal fits u32");
        states_generated += 1;

        let make_init_trace = || {
            vec![TraceState {
                action_label: "Initial predicate".to_owned(),
                state: aval_slice_to_state(s0, ctx.shapes()),
            }]
        };

        let mut init_cache = cache_storage.session(&init_bump);
        for (prop_name, init_expr, span) in &checks.init_checks {
            match fast
                .eval_expr_fast(
                    ctx,
                    &init_bump,
                    Some(&mut init_cache),
                    init_expr,
                    s0,
                    None,
                    false,
                )
                .and_then(|v| v.as_bool(*span))
            {
                Ok(true) => {}
                Ok(false) => {
                    early_outcome = Some(Box::new(CheckOutcome::Violated(
                        Violation::ActionProperty {
                            label: prop_name.clone(),
                            span: Some(*span),
                            in_init: true,
                            trace: make_init_trace(),
                        },
                        CheckStats {
                            states_generated,
                            distinct_states: fpset.len(),
                            duration_ms: duration_ms(start),
                            ..CheckStats::default()
                        },
                    )));
                    return Ok(false);
                }
                Err(err) => {
                    early_outcome = Some(Box::new(CheckOutcome::Violated(
                        eval_err_to_violation(&err, 75, true, make_init_trace()),
                        CheckStats {
                            states_generated,
                            distinct_states: fpset.len(),
                            duration_ms: duration_ms(start),
                            ..CheckStats::default()
                        },
                    )));
                    return Ok(false);
                }
            }
        }

        // CRITICAL: Never skip invariants on initial states (`in_init == true`), even if `read_vars == 0`.
        if let Some(violation) = check_fast_invariants(
            fast,
            ctx,
            &init_bump,
            &mut init_cache,
            &checks.invs,
            &checks.box_invs,
            s0,
            u128::MAX,
            true,
            make_init_trace,
        ) {
            early_outcome = Some(Box::new(CheckOutcome::Violated(
                violation,
                CheckStats {
                    states_generated,
                    distinct_states: fpset.len(),
                    duration_ms: duration_ms(start),
                    ..CheckStats::default()
                },
            )));
            return Ok(false);
        }

        if !resolved.constraints.is_empty() {
            match eval_constraints_fast(
                fast,
                ctx,
                &init_bump,
                Some(&mut init_cache),
                &resolved.constraints,
                s0,
            ) {
                Ok(true) => {}
                Ok(false) => return Ok(true),
                Err(err) => {
                    early_outcome = Some(Box::new(CheckOutcome::Violated(
                        eval_err_to_violation(&err, 75, true, make_init_trace()),
                        CheckStats {
                            states_generated,
                            distinct_states: fpset.len(),
                            duration_ms: duration_ms(start),
                            ..CheckStats::default()
                        },
                    )));
                    return Ok(false);
                }
            }
        }

        let mut fp_cache = cache_storage.session(&init_bump);
        let mut var_fp_buf = [0u128; 128];
        let child_var_fps = if fp_mode == IncrFpMode::None {
            &mut [][..]
        } else {
            &mut var_fp_buf[..num_vars]
        };
        let (fp, win_perm) = match compute_state_fp_fast(
            fast,
            ctx,
            &init_bump,
            Some(&mut fp_cache),
            resolved,
            s0,
            None,
            None,
            u128::MAX,
            fp_mode,
            &mut sym_cache,
            child_var_fps,
        ) {
            Ok(res) => res,
            Err(err) => {
                early_outcome = Some(Box::new(CheckOutcome::Violated(
                    eval_err_to_violation(&err, 75, true, Vec::new()),
                    CheckStats {
                        states_generated,
                        distinct_states: fpset.len(),
                        duration_ms: duration_ms(start),
                        ..CheckStats::default()
                    },
                )));
                return Ok(false);
            }
        };

        if !fpset.insert(fp) {
            return Ok(true);
        }

        let _ = u32::try_from(trace_table.len()).expect("state count fits u32");
        trace_table.push(TraceEntry {
            parent_id: u32::MAX,
            tr_ord: cur_ord,
        });
        for &v in s0 {
            // SAFETY: `ctx._immortal_arena` outlives `keep_bump` and `states` for the entire BFS run.
            states.push(unsafe { v.clone_in_borrowing_immortal(&keep_bump) }.raw_parts());
        }
        if fp_mode != IncrFpMode::None {
            var_fps.extend_from_slice(child_var_fps);
        }
        if fp_mode == IncrFpMode::Plain {
            state_fps.push(fp);
        }
        if fp_mode == IncrFpMode::Sym {
            var_fp_perms.push(win_perm);
        }
        if use_stutter_bits {
            stutter_ok_bits.push(static_reflexive_bits);
        }
        Ok(true)
    };

    let init_res = if let Some(init_op) = resolved.init_op {
        fast.generate_init_fast(ctx, &init_bump, init_op, &mut process_init)
    } else {
        let hir = HirEvaluator::new(std::sync::Arc::new(ctx.spec().clone()));
        let rt_init = hir
            .generate_init_expr(ctx.runtime(), &resolved.init_expr)
            .and_then(|vec_s| {
                let mut avals = Vec::with_capacity(vec_s.len());
                for st in vec_s {
                    let mut row = Vec::with_capacity(st.0.len());
                    for val in &st.0 {
                        row.push(AVal::from_value(val, ctx.shapes(), &init_bump)?);
                    }
                    avals.push(row);
                }
                Ok(avals)
            });
        match rt_init {
            Ok(rows) => {
                let mut res = Ok(());
                for row in &rows {
                    match process_init(row) {
                        Ok(true) => {}
                        Ok(false) => break,
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                }
                res
            }
            Err(e) => Err(e),
        }
    };

    if let Some(outcome) = early_outcome {
        return Err(outcome);
    }
    if let Err(err) = init_res {
        return Err(Box::new(CheckOutcome::Violated(
            eval_err_to_violation(&err, 75, true, Vec::new()),
            CheckStats {
                duration_ms: duration_ms(start),
                ..CheckStats::default()
            },
        )));
    }
    let n0 = trace_table.len();
    let (chunks, chunk_ends) = if n0 > 0 {
        (
            vec![LevelChunk {
                states,
                var_fps,
                state_fps,
                var_fp_perms,
                stutter_ok_bits,
                num_states: n0,
            }],
            vec![n0],
        )
    } else {
        (Vec::new(), Vec::new())
    };
    Ok((
        LevelState {
            arenas: vec![keep_bump.into_frozen()],
            chunks,
            chunk_ends,
            base_trace_id: 0,
            total_states: n0,
        },
        trace_table,
        states_generated,
    ))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_bfs_sequential(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    checks: &FastChecks,
    fpset: &FpSet128,
    check_deadlock: bool,
    fp_mode: IncrFpMode,
    num_vars: usize,
    memo0_slot_deps: &[(bool, u128)],
    l2_enabled: bool,
    mut level: LevelState,
    trace_table: &mut Vec<TraceEntry>,
    states_generated: &mut u64,
    start: &Instant,
) -> Result<usize, Box<CheckOutcome>> {
    let mut max_depth = 0usize;
    let mut reclaim_pool: Vec<FrozenArena> = Vec::new();
    let mut reclaim_chunks: Vec<LevelChunk> = Vec::new();
    let mut scratch = Bump::new();
    let counts = fast.memo_counts();
    let mut parent_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
    let mut child_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
    let mut action_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
    let mut l2 = WorkerL2::new(memo0_slot_deps, l2_enabled);
    let mut dup_cache: Box<[[u128; 4]; 8192]> = vec![[0u128; 4]; 8192]
        .into_boxed_slice()
        .try_into()
        .expect("dup_cache len is 8192");
    let dummy_abort = AtomicBool::new(false);

    while level.num_states() > 0 {
        let out_bump = reclaim_pool.pop().map_or_else(Bump::new, Bump::from_frozen);
        let rc = reclaim_chunks.pop().unwrap_or(LevelChunk {
            states: Vec::new(),
            var_fps: Vec::new(),
            state_fps: Vec::new(),
            var_fp_perms: Vec::new(),
            stutter_ok_bits: Vec::new(),
            num_states: 0,
        });
        let mut out = WorkerOut {
            frozen_arena: None,
            next_states: rc.states,
            next_var_fps: rc.var_fps,
            next_state_fps: rc.state_fps,
            next_var_fp_perms: rc.var_fp_perms,
            next_stutter_ok_bits: rc.stutter_ok_bits,
            next_traces: Vec::new(),
            generated: 0,
            violation: None,
        };

        let n_states = level.num_states();
        expand_range_fast(
            fast,
            ctx,
            resolved,
            checks,
            fpset,
            check_deadlock,
            fp_mode,
            num_vars,
            &ctx.spec().module_names,
            &level,
            trace_table,
            0..n_states,
            &dummy_abort,
            &mut scratch,
            &out_bump,
            &mut parent_cache_storage,
            &mut child_cache_storage,
            &mut action_cache_storage,
            &mut l2,
            &mut dup_cache,
            &mut out,
        );

        *states_generated += out.generated;
        if let Some(violation) = out.violation {
            let queue_left = out.next_traces.len();
            return Err(Box::new(CheckOutcome::Violated(
                violation,
                CheckStats {
                    states_generated: *states_generated,
                    distinct_states: fpset.len(),
                    queue_left,
                    max_depth,
                    states_checked: fpset.len(),
                    duration_ms: duration_ms(start),
                },
            )));
        }

        let next_count = out.next_traces.len();
        let base_trace_id = u32::try_from(trace_table.len()).expect("state count fits u32");
        trace_table.extend_from_slice(&out.next_traces);

        if next_count > 0 {
            max_depth += 1;
        }
        reclaim_pool.extend(level.arenas);
        reclaim_chunks.extend(level.chunks.into_iter().map(LevelChunk::cleared));
        let (chunks, chunk_ends) = if next_count > 0 {
            (
                vec![LevelChunk {
                    states: out.next_states,
                    var_fps: out.next_var_fps,
                    state_fps: out.next_state_fps,
                    var_fp_perms: out.next_var_fp_perms,
                    stutter_ok_bits: out.next_stutter_ok_bits,
                    num_states: next_count,
                }],
                vec![next_count],
            )
        } else {
            let empty_chunk = LevelChunk {
                states: out.next_states,
                var_fps: out.next_var_fps,
                state_fps: out.next_state_fps,
                var_fp_perms: out.next_var_fp_perms,
                stutter_ok_bits: out.next_stutter_ok_bits,
                num_states: 0,
            };
            reclaim_chunks.push(empty_chunk.cleared());
            (Vec::new(), Vec::new())
        };
        level = LevelState {
            arenas: vec![out_bump.into_frozen()],
            chunks,
            chunk_ends,
            base_trace_id,
            total_states: next_count,
        };
    }

    Ok(max_depth)
}

#[allow(clippy::too_many_arguments)]
fn worker_run_level(
    shared: &SharedBfs<'_>,
    worker_id: usize,
    num_workers: usize,
    scratch: &mut Bump,
    parent_cache_storage: &mut StateCacheStorage,
    child_cache_storage: &mut StateCacheStorage,
    action_cache_storage: &mut StateCacheStorage,
    l2: &mut WorkerL2,
    dup_cache: &mut [[u128; 4]; 8192],
) {
    let level_guard = shared.level.read().expect("level RwLock poisoned");
    let traces_guard = shared.trace_table.read().expect("trace RwLock poisoned");
    let mut out = shared.slots[worker_id].lock().expect("slot mutex poisoned");
    let out_bump = out
        .frozen_arena
        .take()
        .map_or_else(Bump::new, Bump::from_frozen);
    if let Some(level) = level_guard.as_ref() {
        let total = level.num_states();
        let chunk = (total / (num_workers * 8)).clamp(1, 64);
        loop {
            if shared.abort.load(Ordering::Relaxed) || out.violation.is_some() {
                break;
            }
            let begin = shared.cursor.fetch_add(chunk, Ordering::Relaxed);
            if begin >= total {
                break;
            }
            let end = (begin + chunk).min(total);
            expand_range_fast(
                shared.fast,
                shared.ctx,
                shared.resolved,
                shared.checks,
                shared.fpset,
                shared.check_deadlock,
                shared.fp_mode,
                shared.num_vars,
                shared.module_names,
                level,
                &traces_guard,
                begin..end,
                &shared.abort,
                scratch,
                &out_bump,
                parent_cache_storage,
                child_cache_storage,
                action_cache_storage,
                l2,
                dup_cache,
                &mut out,
            );
        }
    }
    out.frozen_arena = Some(out_bump.into_frozen());
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_bfs_parallel(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    checks: &FastChecks,
    fpset: &FpSet128,
    check_deadlock: bool,
    fp_mode: IncrFpMode,
    num_vars: usize,
    num_workers: usize,
    memo0_slot_deps: &[(bool, u128)],
    l2_enabled: bool,
    init_level: LevelState,
    init_traces: Vec<TraceEntry>,
    states_generated: &mut u64,
    start: &Instant,
) -> Result<usize, Box<CheckOutcome>> {
    let mut slots = Vec::with_capacity(num_workers);
    for _ in 0..num_workers {
        slots.push(Mutex::new(WorkerOut {
            frozen_arena: None,
            next_states: Vec::new(),
            next_var_fps: Vec::new(),
            next_state_fps: Vec::new(),
            next_var_fp_perms: Vec::new(),
            next_stutter_ok_bits: Vec::new(),
            next_traces: Vec::new(),
            generated: 0,
            violation: None,
        }));
    }

    let shared = SharedBfs {
        fast,
        ctx,
        resolved,
        checks,
        fpset,
        check_deadlock,
        fp_mode,
        num_vars,
        module_names: &ctx.spec().module_names,
        memo0_slot_deps,
        l2_enabled,
        gate_start: LevelGate::new(usize::MAX),
        gate_end: LevelGate::new(usize::MAX),
        cursor: AtomicUsize::new(0),
        abort: AtomicBool::new(false),
        done: AtomicBool::new(false),
        level: RwLock::new(Some(init_level)),
        trace_table: RwLock::new(init_traces),
        slots,
    };

    let panic_payload: Mutex<Option<Box<dyn std::any::Any + Send>>> = Mutex::new(None);
    let worker_loop = |worker_id: usize| {
        let mut scratch = Bump::new();
        let counts = fast.memo_counts();
        let mut parent_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut child_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut action_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut l2 = WorkerL2::new(shared.memo0_slot_deps, shared.l2_enabled);
        let mut dup_cache: Box<[[u128; 4]; 8192]> = vec![[0u128; 4]; 8192]
            .into_boxed_slice()
            .try_into()
            .expect("dup_cache len is 8192");

        loop {
            if !shared.gate_start.wait() || shared.done.load(Ordering::Acquire) {
                break;
            }
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker_run_level(
                    &shared,
                    worker_id,
                    num_workers,
                    &mut scratch,
                    &mut parent_cache_storage,
                    &mut child_cache_storage,
                    &mut action_cache_storage,
                    &mut l2,
                    &mut dup_cache,
                );
            })) {
                shared.abort.store(true, Ordering::Release);
                let mut guard = panic_payload
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.is_none() {
                    *guard = Some(payload);
                }
            }
            if !shared.gate_end.wait() {
                break;
            }
        }
    };

    let mut max_depth = 0usize;
    let mut early_outcome: Option<Box<CheckOutcome>> = None;

    std::thread::scope(|scope| {
        struct GateAbortGuard<'a> {
            done: &'a AtomicBool,
            gate_start: &'a LevelGate,
            gate_end: &'a LevelGate,
            active: bool,
        }

        impl Drop for GateAbortGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    self.done.store(true, Ordering::Release);
                    self.gate_start.abort();
                    self.gate_end.abort();
                }
            }
        }

        let mut workers_at_start = GateAbortGuard {
            done: &shared.done,
            gate_start: &shared.gate_start,
            gate_end: &shared.gate_end,
            active: true,
        };

        let worker_fn = &worker_loop;
        for wid in 1..num_workers {
            if let Err(err) =
                std::thread::Builder::new().spawn_scoped(scope, move || worker_fn(wid))
            {
                early_outcome = Some(Box::new(CheckOutcome::Violated(
                    Violation::EvalFailure {
                        exit_code: 75,
                        message: format!("Failed to spawn BFS worker thread: {err}"),
                        trace: Vec::new(),
                    },
                    CheckStats {
                        states_generated: *states_generated,
                        distinct_states: shared.fpset.len(),
                        queue_left: 0,
                        max_depth,
                        states_checked: shared.fpset.len(),
                        duration_ms: duration_ms(start),
                    },
                )));
                return;
            }
        }
        shared.gate_start.set_participants(num_workers);
        shared.gate_end.set_participants(num_workers);

        let mut reclaim_pool: Vec<FrozenArena> = Vec::new();
        let mut reclaim_chunks: Vec<LevelChunk> = Vec::new();
        let mut scratch = Bump::new();
        let counts = fast.memo_counts();
        let mut parent_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut child_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut action_cache_storage = StateCacheStorage::new(counts.0, counts.1, counts.2);
        let mut l2 = WorkerL2::new(shared.memo0_slot_deps, shared.l2_enabled);
        let mut dup_cache: Box<[[u128; 4]; 8192]> = vec![[0u128; 4]; 8192]
            .into_boxed_slice()
            .try_into()
            .expect("dup_cache len is 8192");

        loop {
            let empty = {
                let guard = shared.level.read().expect("level RwLock poisoned");
                guard.as_ref().is_none_or(|l| l.num_states() == 0)
            };
            if empty {
                shared.done.store(true, Ordering::Release);
                workers_at_start.active = false;
                shared.gate_start.wait();
                break;
            }

            shared.cursor.store(0, Ordering::Release);
            shared.abort.store(false, Ordering::Release);
            workers_at_start.active = false;
            shared.gate_start.wait();

            // Coordinator acts as worker 0 as well.
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                worker_run_level(
                    &shared,
                    0,
                    num_workers,
                    &mut scratch,
                    &mut parent_cache_storage,
                    &mut child_cache_storage,
                    &mut action_cache_storage,
                    &mut l2,
                    &mut dup_cache,
                );
            })) {
                shared.abort.store(true, Ordering::Release);
                let mut guard = panic_payload
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.is_none() {
                    *guard = Some(payload);
                }
            }
            shared.gate_end.wait();
            workers_at_start.active = true;

            if panic_payload
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
            {
                shared.done.store(true, Ordering::Release);
                workers_at_start.active = false;
                shared.gate_start.wait();
                break;
            }

            // O(W) zero-merge handoff between levels: take worker chunks as-is and swap back cleared Vecs.
            let prev_level = shared
                .level
                .write()
                .expect("level RwLock poisoned")
                .take()
                .expect("level present");
            reclaim_pool.extend(prev_level.arenas);
            reclaim_chunks.extend(prev_level.chunks.into_iter().map(LevelChunk::cleared));

            let mut first_violation: Option<Violation> = None;
            let mut total_next_states = 0usize;
            for slot_mux in &shared.slots {
                let s = slot_mux.lock().expect("slot mutex poisoned");
                *states_generated += s.generated;
                total_next_states += s.next_traces.len();
                if first_violation.is_none() && s.violation.is_some() {
                    first_violation.clone_from(&s.violation);
                }
            }

            if let Some(violation) = first_violation {
                early_outcome = Some(Box::new(CheckOutcome::Violated(
                    violation,
                    CheckStats {
                        states_generated: *states_generated,
                        distinct_states: shared.fpset.len(),
                        queue_left: total_next_states,
                        max_depth,
                        states_checked: shared.fpset.len(),
                        duration_ms: duration_ms(start),
                    },
                )));
                shared.done.store(true, Ordering::Release);
                workers_at_start.active = false;
                shared.gate_start.wait();
                break;
            }

            let mut chunks = Vec::with_capacity(shared.slots.len());
            let mut chunk_ends = Vec::with_capacity(shared.slots.len());
            let mut next_arenas = Vec::with_capacity(num_workers);
            let mut running = 0usize;
            let base_trace_id = {
                let mut traces_w = shared.trace_table.write().expect("trace RwLock poisoned");
                let base = u32::try_from(traces_w.len()).expect("state count fits u32");
                traces_w.reserve(total_next_states);
                for slot_mux in &shared.slots {
                    let mut s = slot_mux.lock().expect("slot mutex poisoned");
                    let cnt = s.next_traces.len();
                    if cnt > 0 {
                        traces_w.extend_from_slice(&s.next_traces);
                        s.next_traces.clear();
                        let rc = reclaim_chunks.pop().unwrap_or(LevelChunk {
                            states: Vec::new(),
                            var_fps: Vec::new(),
                            state_fps: Vec::new(),
                            var_fp_perms: Vec::new(),
                            stutter_ok_bits: Vec::new(),
                            num_states: 0,
                        });
                        let states = std::mem::replace(&mut s.next_states, rc.states);
                        let var_fps = std::mem::replace(&mut s.next_var_fps, rc.var_fps);
                        let state_fps = std::mem::replace(&mut s.next_state_fps, rc.state_fps);
                        let var_fp_perms =
                            std::mem::replace(&mut s.next_var_fp_perms, rc.var_fp_perms);
                        let stutter_ok_bits =
                            std::mem::replace(&mut s.next_stutter_ok_bits, rc.stutter_ok_bits);
                        running += cnt;
                        chunks.push(LevelChunk {
                            states,
                            var_fps,
                            state_fps,
                            var_fp_perms,
                            stutter_ok_bits,
                            num_states: cnt,
                        });
                        chunk_ends.push(running);
                    }
                    s.generated = 0;
                    s.violation = None;
                    if let Some(finished_arena) = s.frozen_arena.take() {
                        next_arenas.push(finished_arena);
                    }
                    s.frozen_arena = reclaim_pool.pop();
                }
                base
            };

            if total_next_states > 0 {
                max_depth += 1;
            }
            *shared.level.write().expect("level RwLock poisoned") = Some(LevelState {
                arenas: next_arenas,
                chunks,
                chunk_ends,
                base_trace_id,
                total_states: total_next_states,
            });
        }
    });

    if let Some(payload) = panic_payload
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        std::panic::resume_unwind(payload);
    }

    if let Some(outcome) = early_outcome {
        return Err(outcome);
    }
    Ok(max_depth)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn expand_range_fast(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    checks: &FastChecks,
    fpset: &FpSet128,
    check_deadlock: bool,
    fp_mode: IncrFpMode,
    num_vars: usize,
    module_names: &[String],
    level: &LevelState,
    trace_table: &[TraceEntry],
    range: std::ops::Range<usize>,
    abort: &AtomicBool,
    scratch: &mut Bump,
    out_bump: &Bump,
    parent_cache_storage: &mut StateCacheStorage,
    child_cache_storage: &mut StateCacheStorage,
    action_cache_storage: &mut StateCacheStorage,
    l2: &mut WorkerL2,
    dup_cache: &mut [[u128; 4]; 8192],
    out: &mut WorkerOut,
) {
    if range.is_empty() {
        return;
    }
    let mut stack_vars = [AVal::bool_val(false); 64];
    let mut sym_cache = SymParentCache::new();
    let mut var_fp_buf = [0u128; 128];
    let (
        use_stutter_bits,
        static_reflexive_bits,
        all_props_stutter_mask,
        all_props_primed_union,
        all_props_skippable,
    ) = compute_action_stutter_masks(&checks.action_props);
    let mut plain_delta_vars = [0u8; 16];
    let mut plain_delta_fps = [0u128; 16];
    let mut parent_cloned_in_out = [(0u64, 0u64); 64];
    let mut dup_way: usize = 0;

    let mut chunk_idx = level.chunk_ends.partition_point(|&end| end <= range.start);
    let mut chunk_base = if chunk_idx == 0 {
        0
    } else {
        level.chunk_ends[chunk_idx - 1]
    };
    let mut local_idx = range.start - chunk_base;

    for idx in range {
        if abort.load(Ordering::Relaxed) || out.violation.is_some() {
            break;
        }
        while local_idx >= level.chunks[chunk_idx].num_states {
            chunk_base += level.chunks[chunk_idx].num_states;
            chunk_idx += 1;
            local_idx = idx - chunk_base;
        }
        scratch.reset();
        l2.begin_parent();
        let chunk = &level.chunks[chunk_idx];
        let parent_tid = level.base_trace_id + u32::try_from(idx).expect("state count fits u32");
        let raw_start = local_idx * num_vars;
        let raw_end = raw_start + num_vars;
        let cur_raw = &chunk.states[raw_start..raw_end];
        let parent_var_fps = if fp_mode == IncrFpMode::None {
            None
        } else {
            Some(&chunk.var_fps[raw_start..raw_end])
        };
        let parent_state_fp = if fp_mode == IncrFpMode::Plain {
            chunk.state_fps[local_idx]
        } else {
            0
        };
        let parent_win_perm = if fp_mode == IncrFpMode::Sym {
            chunk.var_fp_perms[local_idx]
        } else {
            0
        };
        if fp_mode == IncrFpMode::Sym
            && let Some(sym) = ctx.symmetry_group()
        {
            sym_cache.begin_parent(
                sym.perms().len(),
                num_vars,
                Some(parent_win_perm),
                parent_var_fps,
            );
        }
        let mut stutter_ok_mask = if use_stutter_bits && local_idx < chunk.stutter_ok_bits.len() {
            chunk.stutter_ok_bits[local_idx] | static_reflexive_bits
        } else {
            static_reflexive_bits
        };
        let mut stutter_bad_mask = 0u64;
        let mut parent_cloned_mask = 0u64;
        local_idx += 1;

        let cur: &[AVal<'_>] = if num_vars <= 64 {
            for v in 0..num_vars {
                let (h, p) = cur_raw[v];
                // SAFETY: All non-immortal pointers in `cur_raw` belong to `level.arenas`,
                // which remains frozen for the entire call to `expand_range_fast`.
                stack_vars[v] = unsafe { AVal::from_raw_parts(h, p) };
            }
            &stack_vars[..num_vars]
        } else {
            scratch.alloc_from_iter_len(
                num_vars,
                cur_raw
                    .iter()
                    // SAFETY: Same lifetime guarantee from `level.arenas`.
                    .map(|&(h, p)| unsafe { AVal::from_raw_parts(h, p) }),
            )
        };

        let mut tr_ord: u32 = 0;
        let mut any_valid_transition = false;

        let next_res = {
            let l2_enabled = l2.enabled;
            let l2_arena = &l2.arena;
            let parent_l2 = &mut l2.parent;
            let child_l2 = &mut l2.child;
            let mut p_cache = if l2_enabled && let Some(p_fps) = parent_var_fps {
                // SAFETY: `ctx._immortal_arena` outlives this worker's `l2_arena`.
                unsafe {
                    parent_cache_storage.session_l2(
                        scratch,
                        parent_l2,
                        l2_arena,
                        p_fps,
                        parent_win_perm,
                    )
                }
            } else {
                parent_cache_storage.session(scratch)
            };
            let mut a_cache = (!resolved.action_constraints.is_empty()
                || !checks.action_props.is_empty())
            .then(|| action_cache_storage.session(scratch));
            let mut emit = bind_sink(
                scratch,
                |next_vars, changed_vars, act_name, act_span| -> EvalResult<bool> {
                    if abort.load(Ordering::Relaxed) || out.violation.is_some() {
                        return Ok(false);
                    }
                    let cur_ord = tr_ord;
                    tr_ord = tr_ord.checked_add(1).expect("transition ordinal fits u32");
                    any_valid_transition = true;

                    let make_last_trace = || {
                        let mut trace =
                            reconstruct_trace_fast(fast, ctx, resolved, trace_table, parent_tid);
                        trace.push(TraceState {
                            action_label: format_action_label(act_name, act_span, module_names),
                            state: aval_slice_to_state(next_vars, ctx.shapes()),
                        });
                        trace
                    };

                    let skip_all_props = checks.action_props.is_empty()
                        || (all_props_skippable
                            && (stutter_ok_mask & all_props_stutter_mask)
                                == all_props_stutter_mask
                            && (all_props_primed_union & changed_vars) == 0);
                    if !skip_all_props {
                        for (pi, prop) in checks.action_props.iter().enumerate() {
                            if pi < 64
                                && prop.action_skippable
                                && (prop.action_primed_vars & changed_vars) == 0
                            {
                                let bit = 1u64 << pi;
                                if (stutter_ok_mask & bit) != 0 {
                                    continue;
                                }
                                if (stutter_bad_mask & bit) == 0 {
                                    let ok = matches!(
                                        eval_action_only_fast(
                                            fast,
                                            ctx,
                                            scratch,
                                            a_cache.as_mut(),
                                            prop,
                                            cur,
                                            cur,
                                        ),
                                        Ok(true)
                                    );
                                    if ok {
                                        stutter_ok_mask |= bit;
                                        continue;
                                    }
                                    stutter_bad_mask |= bit;
                                }
                            }
                            match eval_box_action_fast(
                                fast,
                                ctx,
                                scratch,
                                a_cache.as_mut(),
                                prop,
                                cur,
                                next_vars,
                            ) {
                                Ok(true) => {}
                                Ok(false) => {
                                    out.violation = Some(Violation::ActionProperty {
                                        label: prop.prop.display_label.clone(),
                                        span: prop.prop.span,
                                        in_init: false,
                                        trace: make_last_trace(),
                                    });
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                                Err(err) => {
                                    let code =
                                        if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                                            14
                                        } else {
                                            77
                                        };
                                    out.violation = Some(eval_err_to_violation(
                                        &err,
                                        code,
                                        false,
                                        make_last_trace(),
                                    ));
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                        }
                    }

                    out.generated += 1;
                    let has_constraints =
                        !resolved.action_constraints.is_empty() || !resolved.constraints.is_empty();
                    if has_constraints {
                        if !checks.invs.is_empty() || !checks.box_invs.is_empty() {
                            let mut inv_cache = child_cache_storage.session(scratch);
                            if let Some(violation) = check_fast_invariants(
                                fast,
                                ctx,
                                scratch,
                                &mut inv_cache,
                                &checks.invs,
                                &checks.box_invs,
                                next_vars,
                                changed_vars,
                                false,
                                make_last_trace,
                            ) {
                                out.violation = Some(violation);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                        if !resolved.action_constraints.is_empty() {
                            match eval_action_constraints_fast(
                                fast,
                                ctx,
                                scratch,
                                a_cache.as_mut(),
                                &resolved.action_constraints,
                                cur,
                                next_vars,
                            ) {
                                Ok(true) => {}
                                Ok(false) => return Ok(true),
                                Err(err) => {
                                    let code = constraint_err_code(&err);
                                    out.violation = Some(eval_err_to_violation(
                                        &err,
                                        code,
                                        false,
                                        make_last_trace(),
                                    ));
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                        }
                        if !resolved.constraints.is_empty() {
                            let mut c_cache = child_cache_storage.session(scratch);
                            match eval_constraints_fast(
                                fast,
                                ctx,
                                scratch,
                                Some(&mut c_cache),
                                &resolved.constraints,
                                next_vars,
                            ) {
                                Ok(true) => {}
                                Ok(false) => return Ok(true),
                                Err(err) => {
                                    let code = constraint_err_code(&err);
                                    out.violation = Some(eval_err_to_violation(
                                        &err,
                                        code,
                                        false,
                                        make_last_trace(),
                                    ));
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                        }
                    }

                    let mut plain_delta_len = 0usize;
                    let (fp, win_perm) = if fp_mode == IncrFpMode::Plain {
                        let p_fps = parent_var_fps.expect("Plain mode provides parent_var_fps");
                        let mut h = parent_state_fp;
                        let mut m = changed_vars;
                        while m != 0 {
                            let v = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if v < num_vars && !next_vars[v].bitwise_eq(cur[v]) {
                                match fingerprint128_aval_nosym(next_vars[v], ctx.shapes()) {
                                    Ok(new_vfp) => {
                                        h ^= plain_var_contrib(v, p_fps[v])
                                            ^ plain_var_contrib(v, new_vfp);
                                        if plain_delta_len < 16 {
                                            plain_delta_vars[plain_delta_len] =
                                                u8::try_from(v).expect("Plain mode v < 128");
                                            plain_delta_fps[plain_delta_len] = new_vfp;
                                        }
                                        plain_delta_len += 1;
                                    }
                                    Err(err) => {
                                        out.violation = Some(eval_err_to_violation(
                                            &err,
                                            75,
                                            false,
                                            make_last_trace(),
                                        ));
                                        abort.store(true, Ordering::Release);
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                        (h, 0u32)
                    } else {
                        let child_var_fps = if fp_mode == IncrFpMode::None {
                            &mut [][..]
                        } else {
                            &mut var_fp_buf[..num_vars]
                        };
                        let mut view_cache = if resolved.view.is_some() {
                            Some(child_cache_storage.session(scratch))
                        } else {
                            None
                        };
                        match compute_state_fp_fast(
                            fast,
                            ctx,
                            scratch,
                            view_cache.as_mut(),
                            resolved,
                            next_vars,
                            Some(cur),
                            parent_var_fps,
                            changed_vars,
                            fp_mode,
                            &mut sym_cache,
                            child_var_fps,
                        ) {
                            Ok(res) => res,
                            Err(err) => {
                                out.violation =
                                    Some(eval_err_to_violation(&err, 75, false, make_last_trace()));
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                    };

                    if fp != 0 {
                        #[allow(clippy::cast_possible_truncation)]
                        let dslot = ((fp as usize) ^ ((fp >> 64) as usize)) & 8191;
                        let bucket = &mut dup_cache[dslot];
                        if bucket[0] == fp || bucket[1] == fp || bucket[2] == fp || bucket[3] == fp
                        {
                            return Ok(true);
                        }
                        bucket[dup_way & 3] = fp;
                        dup_way = dup_way.wrapping_add(1);
                    }

                    if fpset.insert(fp) {
                        if fp_mode == IncrFpMode::Plain {
                            let p_fps = parent_var_fps.expect("Plain mode provides parent_var_fps");
                            var_fp_buf[..num_vars].copy_from_slice(p_fps);
                            if plain_delta_len <= 16 {
                                for di in 0..plain_delta_len {
                                    var_fp_buf[usize::from(plain_delta_vars[di])] =
                                        plain_delta_fps[di];
                                }
                            } else {
                                let mut m = changed_vars;
                                while m != 0 {
                                    let v = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    if v < num_vars && !next_vars[v].bitwise_eq(cur[v]) {
                                        var_fp_buf[v] =
                                            fingerprint128_aval_nosym(next_vars[v], ctx.shapes())
                                                .expect("child variable already hashed cleanly");
                                    }
                                }
                            }
                        }
                        if !has_constraints
                            && (!checks.invs.is_empty() || !checks.box_invs.is_empty())
                        {
                            let mut inv_cache = if l2_enabled && fp_mode != IncrFpMode::None {
                                // SAFETY: `ctx._immortal_arena` outlives this worker's `l2_arena`.
                                unsafe {
                                    child_cache_storage.session_l2(
                                        scratch,
                                        child_l2,
                                        l2_arena,
                                        &var_fp_buf[..num_vars],
                                        win_perm,
                                    )
                                }
                            } else {
                                child_cache_storage.session(scratch)
                            };
                            if let Some(violation) = check_fast_invariants(
                                fast,
                                ctx,
                                scratch,
                                &mut inv_cache,
                                &checks.invs,
                                &checks.box_invs,
                                next_vars,
                                changed_vars,
                                false,
                                make_last_trace,
                            ) {
                                out.violation = Some(violation);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }

                        if num_vars <= 64 {
                            let mut row = [(0u64, 0u64); 64];
                            for (v, &val) in next_vars.iter().enumerate() {
                                row[v] = if val.is_immediate_value() || val.is_immortal() {
                                    val.raw_parts()
                                } else if val.bitwise_eq(cur[v]) {
                                    let bit = 1u64 << v;
                                    if (parent_cloned_mask & bit) != 0 {
                                        parent_cloned_in_out[v]
                                    } else {
                                        // SAFETY: `ctx._immortal_arena` outlives all level arenas in `run_fast_bfs`.
                                        let cloned =
                                            unsafe { val.clone_in_borrowing_immortal(out_bump) }
                                                .raw_parts();
                                        parent_cloned_in_out[v] = cloned;
                                        parent_cloned_mask |= bit;
                                        cloned
                                    }
                                } else {
                                    // SAFETY: `ctx._immortal_arena` outlives all level arenas in `run_fast_bfs`.
                                    unsafe { val.clone_in_borrowing_immortal(out_bump) }.raw_parts()
                                };
                            }
                            out.next_states.extend_from_slice(&row[..num_vars]);
                        } else {
                            out.next_states.reserve(num_vars);
                            for (v, &val) in next_vars.iter().enumerate() {
                                let raw = if val.is_immediate_value() || val.is_immortal() {
                                    val.raw_parts()
                                } else if v < 64 && val.bitwise_eq(cur[v]) {
                                    let bit = 1u64 << v;
                                    if (parent_cloned_mask & bit) != 0 {
                                        parent_cloned_in_out[v]
                                    } else {
                                        // SAFETY: `ctx._immortal_arena` outlives all level arenas in `run_fast_bfs`.
                                        let cloned =
                                            unsafe { val.clone_in_borrowing_immortal(out_bump) }
                                                .raw_parts();
                                        parent_cloned_in_out[v] = cloned;
                                        parent_cloned_mask |= bit;
                                        cloned
                                    }
                                } else {
                                    // SAFETY: `ctx._immortal_arena` outlives all level arenas in `run_fast_bfs`.
                                    unsafe { val.clone_in_borrowing_immortal(out_bump) }.raw_parts()
                                };
                                out.next_states.push(raw);
                            }
                        }
                        if fp_mode == IncrFpMode::Plain {
                            out.next_state_fps.push(fp);
                            out.next_var_fps.extend_from_slice(&var_fp_buf[..num_vars]);
                        } else if fp_mode == IncrFpMode::Sym {
                            out.next_var_fps.extend_from_slice(&var_fp_buf[..num_vars]);
                            out.next_var_fp_perms.push(win_perm);
                        }
                        if use_stutter_bits {
                            let mut child_bits = static_reflexive_bits;
                            for (pi, prop) in checks.action_props.iter().enumerate() {
                                if ((stutter_ok_mask >> pi) & 1) != 0
                                    && prop.action_skippable
                                    && (prop.action_stutter_vars & changed_vars) == 0
                                {
                                    child_bits |= 1u64 << pi;
                                }
                            }
                            out.next_stutter_ok_bits.push(child_bits);
                        }
                        out.next_traces.push(TraceEntry {
                            parent_id: parent_tid,
                            tr_ord: cur_ord,
                        });
                    }

                    Ok(true)
                },
            );

            if let Some(next_op) = resolved.next_op {
                fast.generate_next_fast(ctx, scratch, &mut p_cache, next_op, cur, &mut emit)
            } else if let Some(next_expr) = &resolved.next_expr {
                let hir = HirEvaluator::new(std::sync::Arc::new(ctx.spec().clone()));
                let cur_state = aval_slice_to_state(cur, ctx.shapes());
                match hir.generate_next_expr(ctx.runtime(), next_expr, &cur_state) {
                    Ok(trs) => {
                        let mut res = Ok(());
                        for tr in trs {
                            let mut row = Vec::with_capacity(num_vars);
                            let mut ok_conv = true;
                            for val in &tr.state.0 {
                                match AVal::from_value(val, ctx.shapes(), scratch) {
                                    Ok(av) => row.push(av),
                                    Err(err) => {
                                        res = Err(err);
                                        ok_conv = false;
                                        break;
                                    }
                                }
                            }
                            if !ok_conv {
                                break;
                            }
                            match emit(&row, u128::MAX, tr.action_name.as_deref(), tr.span) {
                                Ok(true) => {}
                                Ok(false) => break,
                                Err(err) => {
                                    res = Err(err);
                                    break;
                                }
                            }
                        }
                        res
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            }
        };

        if out.violation.is_some() {
            break;
        }
        if let Err(err) = next_res {
            let trace = reconstruct_trace_fast(fast, ctx, resolved, trace_table, parent_tid);
            let code = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                14
            } else {
                75
            };
            out.violation = Some(eval_err_to_violation(&err, code, false, trace));
            abort.store(true, Ordering::Release);
            break;
        }
        if !any_valid_transition && check_deadlock && !abort.load(Ordering::Relaxed) {
            let trace = reconstruct_trace_fast(fast, ctx, resolved, trace_table, parent_tid);
            out.violation = Some(Violation::Deadlock { trace });
            abort.store(true, Ordering::Release);
            break;
        }
    }
}

fn eval_constraints_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut cache: Option<&mut StateCache<'_, 'a>>,
    constraints: &[OpId],
    state: &[AVal<'a>],
) -> EvalResult<bool> {
    for &op in constraints {
        let span = ctx.spec().op(op).span;
        let val =
            fast.eval_op_fast(ctx, bump, cache.as_deref_mut(), op, state, None, false, &[])?;
        let ok = val.as_bool(span).map_err(|err| {
            if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "CONSTRAINT must evaluate to BOOLEAN".to_owned(),
                    },
                    span,
                )
            } else {
                err
            }
        })?;
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

fn eval_action_constraints_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut cache: Option<&mut StateCache<'_, 'a>>,
    constraints: &[OpId],
    cur: &[AVal<'a>],
    next: &[AVal<'a>],
) -> EvalResult<bool> {
    if constraints.is_empty() {
        return Ok(true);
    }
    for &op in constraints {
        let span = ctx.spec().op(op).span;
        let val = fast.eval_op_fast(
            ctx,
            bump,
            cache.as_deref_mut(),
            op,
            cur,
            Some(next),
            false,
            &[],
        )?;
        let ok = val.as_bool(span).map_err(|err| {
            if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "ACTION_CONSTRAINT must evaluate to BOOLEAN".to_owned(),
                    },
                    span,
                )
            } else {
                err
            }
        })?;
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
fn bind_sink<'a, F>(_: &'a Bump, f: F) -> F
where
    F: FnMut(&[AVal<'a>], u128, Option<&str>, Option<Span>) -> EvalResult<bool>,
{
    f
}

fn eval_action_only_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut cache: Option<&mut StateCache<'_, 'a>>,
    prop: &FastActionProp,
    cur: &[AVal<'a>],
    next: &[AVal<'a>],
) -> EvalResult<bool> {
    let act_val = if let Some((op, sub_idx)) = prop.prop.compiled_target
        && let Some(res) =
            fast.eval_box_action_compiled(ctx, bump, cache.as_deref_mut(), op, sub_idx, cur, next)
    {
        res?
    } else {
        fast.eval_expr_fast(ctx, bump, cache, &prop.prop.action, cur, Some(next), false)?
    };
    act_val.as_bool(prop.prop.span.unwrap_or_default())
}

fn eval_box_action_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut cache: Option<&mut StateCache<'_, 'a>>,
    prop: &FastActionProp,
    cur: &[AVal<'a>],
    next: &[AVal<'a>],
) -> EvalResult<bool> {
    if eval_action_only_fast(fast, ctx, bump, cache.as_deref_mut(), prop, cur, next)? {
        return Ok(true);
    }

    if let Some(mask) = prop.vars_mask {
        let span = prop.prop.vars.span().unwrap_or_default();
        let mut m = mask;
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            if !cur[v].tla_eq(next[v], ctx.shapes(), span)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    let v_cur = fast.eval_expr_fast(
        ctx,
        bump,
        cache.as_deref_mut(),
        &prop.prop.vars,
        cur,
        Some(next),
        false,
    )?;
    let v_nxt = fast.eval_expr_fast(ctx, bump, cache, &prop.prop.vars, cur, Some(next), true)?;
    v_cur.tla_eq(
        v_nxt,
        ctx.shapes(),
        prop.prop.vars.span().unwrap_or_default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_fast_invariants<'a, F>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    cache: &mut StateCache<'_, 'a>,
    invs: &[FastInvCheck],
    box_invs: &[FastBoxInvCheck],
    state: &[AVal<'a>],
    changed_vars: u128,
    in_init: bool,
    make_trace: F,
) -> Option<Violation>
where
    F: FnOnce() -> Vec<TraceState>,
{
    let inv_err_code = if in_init { 75 } else { 76 };
    for inv in invs {
        if !in_init && inv.skippable && (inv.read_vars & changed_vars) == 0 {
            continue;
        }
        let span = ctx.spec().op(inv.op).span;
        let eval_res = if !in_init && !inv.conjunct_masks.is_empty() {
            let mut cmask = 0u64;
            for (ci, &(c_skip, c_vars)) in inv.conjunct_masks.iter().enumerate() {
                if !c_skip || (c_vars & changed_vars) != 0 {
                    cmask |= 1u64 << ci;
                }
            }
            if cmask == 0 {
                continue;
            }
            if let Some(res) =
                fast.eval_inv_masked_fast(ctx, bump, Some(cache), inv.op, state, cmask)
            {
                res
            } else {
                fast.eval_op_fast(ctx, bump, Some(cache), inv.op, state, None, false, &[])
            }
        } else {
            fast.eval_op_fast(ctx, bump, Some(cache), inv.op, state, None, false, &[])
        };
        match eval_res {
            Ok(v) => match v.as_bool(span) {
                Ok(true) => {}
                Ok(false) => {
                    return Some(Violation::Invariant {
                        name: inv.name.clone(),
                        in_init,
                        trace: make_trace(),
                    });
                }
                Err(err) => {
                    let message = if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                        format!("Invariant `{}` did not evaluate to BOOLEAN", inv.name)
                    } else {
                        err.message()
                    };
                    return Some(Violation::EvalFailure {
                        exit_code: inv_err_code,
                        message,
                        trace: make_trace(),
                    });
                }
            },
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

    for binv in box_invs {
        if !in_init && binv.skippable && (binv.read_vars & changed_vars) == 0 {
            continue;
        }
        let eval_res = if let Some((op, sub_idx)) = binv.compiled_target
            && let Some(compiled) =
                fast.eval_box_inv_compiled(ctx, bump, Some(cache), op, sub_idx, state)
        {
            compiled
        } else {
            fast.eval_expr_fast(ctx, bump, Some(cache), &binv.expr, state, None, false)
        };
        match eval_res.and_then(|v| v.as_bool(binv.span)) {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::Invariant {
                    name: binv.name.clone(),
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

#[allow(clippy::too_many_arguments)]
fn compute_state_fp_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    cache: Option<&mut StateCache<'_, 'a>>,
    resolved: &ResolvedSpec,
    state: &[AVal<'a>],
    parent: Option<&[AVal<'a>]>,
    parent_var_fps: Option<&[u128]>,
    changed_vars: u128,
    fp_mode: IncrFpMode,
    sym_cache: &mut SymParentCache,
    out_var_fps: &mut [u128],
) -> EvalResult<(u128, u32)> {
    if let Some(view_op) = resolved.view {
        let view_val = fast.eval_op_fast(ctx, bump, cache, view_op, state, None, false, &[])?;
        let fp = match ctx.symmetry_group() {
            Some(sym) if !sym.is_trivial() => {
                sym.canonical_fp128_aval(&[view_val], ctx.shapes())?
            }
            _ => fingerprint128_aval_nosym(view_val, ctx.shapes())?,
        };
        return Ok((fp, 0));
    }

    if let Some(sym) = ctx.symmetry_group()
        && !sym.is_trivial()
    {
        return if fp_mode == IncrFpMode::Sym {
            sym.canonical_fp128_aval_incremental(
                state,
                parent,
                changed_vars,
                ctx.shapes(),
                Some(sym_cache),
                out_var_fps,
            )
        } else {
            let fp = sym.canonical_fp128_aval(state, ctx.shapes())?;
            Ok((fp, 0))
        };
    }

    if fp_mode == IncrFpMode::Plain {
        if let Some(prev) = parent_var_fps {
            out_var_fps.copy_from_slice(prev);
        } else {
            out_var_fps.fill(0);
        }
        let mut m = changed_vars;
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            if v < state.len() {
                out_var_fps[v] = fingerprint128_aval_nosym(state[v], ctx.shapes())?;
            }
        }
        let fp = plain_state_fp_from_var_fps(out_var_fps);
        return Ok((fp, 0));
    }

    let n_vars = state.len();
    if n_vars <= 64 {
        let mut fps = [0u128; 64];
        for (dst, &v) in fps[..n_vars].iter_mut().zip(state.iter()) {
            *dst = fingerprint128_aval_nosym(v, ctx.shapes())?;
        }
        Ok((fingerprint128_state_from_vars(&fps[..n_vars]), 0))
    } else {
        let mut fps = Vec::with_capacity(n_vars);
        for &v in state {
            fps.push(fingerprint128_aval_nosym(v, ctx.shapes())?);
        }
        Ok((fingerprint128_state_from_vars(&fps), 0))
    }
}

#[cold]
#[allow(clippy::too_many_lines)]
fn reconstruct_trace_fast(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    trace_table: &[TraceEntry],
    mut sid: u32,
) -> Vec<TraceState> {
    let mut chain = Vec::new();
    while sid != u32::MAX {
        let e = trace_table[sid as usize];
        chain.push(e);
        sid = e.parent_id;
    }
    chain.reverse();
    if chain.is_empty() {
        return Vec::new();
    }

    let spec = ctx.spec();
    let num_vars = spec.vars.len();
    let mut trace = Vec::with_capacity(chain.len());

    let keep_init = Bump::new();
    let init_replay_bump = Bump::new();
    let mut cur_raw: Vec<(u64, u64)> = Vec::with_capacity(num_vars);
    let target_init_ord = chain[0].tr_ord;
    let mut ord = 0u32;

    let mut pick_init = |s0: &[AVal<'_>]| -> EvalResult<bool> {
        let cur_ord = ord;
        ord += 1;
        if cur_ord == target_init_ord {
            trace.push(TraceState {
                action_label: "Initial predicate".to_owned(),
                state: aval_slice_to_state(s0, ctx.shapes()),
            });
            for &v in s0 {
                // SAFETY: `ctx._immortal_arena` outlives `keep_init` across trace replay.
                cur_raw.push(unsafe { v.clone_in_borrowing_immortal(&keep_init) }.raw_parts());
            }
            return Ok(false);
        }
        Ok(true)
    };

    if let Some(init_op) = resolved.init_op {
        let _ = fast.generate_init_fast(ctx, &init_replay_bump, init_op, &mut pick_init);
    } else {
        let hir = HirEvaluator::new(std::sync::Arc::new(spec.clone()));
        if let Ok(rows) = hir.generate_init_expr(ctx.runtime(), &resolved.init_expr)
            && let Some(row) = rows.get(target_init_ord as usize)
        {
            trace.push(TraceState {
                action_label: "Initial predicate".to_owned(),
                state: row.clone(),
            });
            for val in &row.0 {
                if let Ok(av) = AVal::from_value(val, ctx.shapes(), &keep_init) {
                    cur_raw.push(av.raw_parts());
                }
            }
        }
    }

    let mut cur_arena = keep_init.into_frozen();
    let counts = fast.memo_counts();
    let mut replay_cache = StateCacheStorage::new(counts.0, counts.1, counts.2);

    for step in &chain[1..] {
        let step_bump = Bump::new();
        let next_keep = Bump::new();
        let mut next_raw: Vec<(u64, u64)> = Vec::with_capacity(num_vars);
        let cur_vals: Vec<AVal<'_>> = cur_raw
            .iter()
            // SAFETY: Pointers in `cur_raw` reside in `cur_arena` which stays alive for this iteration.
            .map(|&(h, p)| unsafe { AVal::from_raw_parts(h, p) })
            .collect();
        let target_ord = step.tr_ord;
        let mut t_ord = 0u32;

        {
            let mut r_cache = replay_cache.session(&step_bump);
            let mut pick_next = |next_vars: &[AVal<'_>],
                                 _changed: u128,
                                 act_name: Option<&str>,
                                 act_span: Option<Span>|
             -> EvalResult<bool> {
                let cur_ord = t_ord;
                t_ord += 1;
                if cur_ord == target_ord {
                    trace.push(TraceState {
                        action_label: format_action_label(act_name, act_span, &spec.module_names),
                        state: aval_slice_to_state(next_vars, ctx.shapes()),
                    });
                    for &v in next_vars {
                        // SAFETY: `ctx._immortal_arena` outlives `next_keep` across trace replay.
                        next_raw
                            .push(unsafe { v.clone_in_borrowing_immortal(&next_keep) }.raw_parts());
                    }
                    return Ok(false);
                }
                Ok(true)
            };

            if let Some(next_op) = resolved.next_op {
                let _ = fast.generate_next_fast(
                    ctx,
                    &step_bump,
                    &mut r_cache,
                    next_op,
                    &cur_vals,
                    &mut pick_next,
                );
            } else if let Some(next_expr) = &resolved.next_expr {
                let hir = HirEvaluator::new(std::sync::Arc::new(spec.clone()));
                let cur_state = aval_slice_to_state(&cur_vals, ctx.shapes());
                if let Ok(trs) = hir.generate_next_expr(ctx.runtime(), next_expr, &cur_state)
                    && let Some(tr) = trs.get(target_ord as usize)
                {
                    trace.push(TraceState {
                        action_label: format_action_label(
                            tr.action_name.as_deref(),
                            tr.span,
                            &spec.module_names,
                        ),
                        state: tr.state.clone(),
                    });
                    for val in &tr.state.0 {
                        if let Ok(av) = AVal::from_value(val, ctx.shapes(), &next_keep) {
                            next_raw.push(av.raw_parts());
                        }
                    }
                }
            }
        }

        cur_raw = next_raw;
        drop(cur_vals);
        cur_arena = next_keep.into_frozen();
    }
    drop(cur_arena);

    trace
}

#[cold]
fn aval_slice_to_state(vars: &[AVal<'_>], shapes: &eistla_ir::ShapeTable) -> State {
    let values: Vec<eistla_ir::Value> = vars.iter().map(|v| v.to_value(shapes)).collect();
    State(values.into_boxed_slice())
}

fn compute_memo0_slot_deps(
    runtime: &RuntimeContext,
    top_inv_raw_ops: &[OpId],
    raw_deps: &[Memo0Dep],
    side_effects: &[bool],
    op_read_vars: &[(bool, u128)],
) -> Vec<(bool, u128)> {
    let eff_levels = runtime.eff_levels();
    let top_inv_ops: HashSet<OpId> = top_inv_raw_ops
        .iter()
        .map(|&op| runtime.resolve_op(op))
        .collect();
    raw_deps
        .iter()
        .map(|dep| match *dep {
            Memo0Dep::None => (false, 0),
            Memo0Dep::Op(op_id) => {
                let eff_op = runtime.resolve_op(op_id);
                let idx = usize::from(op_id.0);
                if !top_inv_ops.contains(&eff_op)
                    && !top_inv_ops.contains(&op_id)
                    && !side_effects.get(idx).copied().unwrap_or(true)
                    && eff_levels.get(idx).copied().unwrap_or(OpLevel::Temporal) <= OpLevel::State
                    && let Some(&(false, mask)) = op_read_vars.get(idx)
                    && mask != 0
                    && mask.count_ones() <= 3
                {
                    (true, mask)
                } else {
                    (false, 0)
                }
            }
            Memo0Dep::Expr {
                direct_vars,
                called_ops,
            } => {
                let mut mask = direct_vars;
                let mut ok = true;
                for &callee in called_ops {
                    let c_idx = usize::from(callee.0);
                    if !side_effects.get(c_idx).copied().unwrap_or(true)
                        && eff_levels.get(c_idx).copied().unwrap_or(OpLevel::Temporal)
                            <= OpLevel::State
                        && let Some(&(false, cm)) = op_read_vars.get(c_idx)
                    {
                        mask |= cm;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && mask != 0 && mask.count_ones() <= 3 {
                    (true, mask)
                } else {
                    (false, 0)
                }
            }
        })
        .collect()
}

fn duration_ms(start: &Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use eistla_ir::{
        CfgFile, CompiledSpec, ConstBinding, HirExpr, ModuleId, OpBody, OpDef, OpId, OpLevel, Span,
        VarDecl,
    };

    use super::compute_memo0_slot_deps;
    use crate::RuntimeContext;
    use crate::fast_ctx::Memo0Dep;

    #[test]
    fn round15_compute_memo0_slot_deps_kills_eff_op_mutation() {
        let sp = Span::default();
        let ops = ["Inv", "Helper", "Other"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| OpDef {
                id: OpId(u16::try_from(i).unwrap()),
                name: name.to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp,
                body: OpBody::Expr(HirExpr::Bool(true)),
                overridable: false,
            })
            .collect();
        let spec = Arc::new(CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: eistla_ir::VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops,
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let cfg = CfgFile {
            invariants: vec!["Inv".to_owned()],
            constants: vec![ConstBinding::Substitute {
                lhs: "Helper".to_owned(),
                rhs: "Inv".to_owned(),
                line: 1,
            }],
            ..CfgFile::default()
        };
        let rt = RuntimeContext::new(spec, cfg, [], 1).expect("rt");
        let deps = compute_memo0_slot_deps(
            &rt,
            &[OpId(0)],
            &[Memo0Dep::Op(OpId(1)), Memo0Dep::Op(OpId(2))],
            &[false, false, false],
            &[(false, 1), (false, 1), (false, 2)],
        );
        // OpId(1) (`Helper`) resolves via override to `Inv` (`OpId(0)`) so must be excluded;
        // OpId(2) (`Other`) is non-invariant and remains eligible.
        assert_eq!(deps, vec![(false, 0), (true, 2)]);
    }
}
