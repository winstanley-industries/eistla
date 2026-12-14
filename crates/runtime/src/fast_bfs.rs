//! Arena-allocated, ping-pong parallel BFS model checker using [`AVal`],
//! incremental 128-bit fingerprinting, invariant skipping, and 8-byte trace replay.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::Instant;

use eistla_ir::{
    AVal, ActionPropCheck, Bump, CheckOutcome, CheckStats, CompiledSpec, EvalContext, EvalError,
    EvalErrorKind, EvalResult, FrozenArena, HirExpr, OpBody, OpId, OpLevel, RunConfig, Span,
    SpecEvaluator, State, TraceState, Value, Violation, classify_cfg_checks_with_ctx,
    fingerprint128_aval_nosym, fingerprint128_state_from_vars, fingerprint128_values,
    plain_var_contrib,
};

use crate::bfs::{
    check_constant_checks, check_postcondition, constraint_err_code, eval_err_to_violation,
    format_action_label, is_inv_type_err_violation, run_bfs,
};
use crate::eval::{
    InitReplayRngGuard, ResolvedSpec, RuntimeContext, check_assumptions,
    compute_op_action_primed_vars, compute_op_read_vars, compute_side_effect_ops,
    expr_action_primed_vars_mask, expr_action_stutter_dep_vars_mask, expr_all_read_vars_mask,
    expr_has_side_effect, expr_is_provably_reflexive_on_stutter, expr_read_vars_mask,
    resolve_spec_directives_with_ctx, spec_uses_random_element, spec_uses_rng,
};
use crate::fast_ctx::{
    CROSS_MEMO_MAX_ARENA_BYTES, CrossMemo0Table, CrossMemoArena, FastEvalCtx, FastSpecEvaluator,
    Memo0Dep, StateCache, StateCacheStorage,
};
use crate::fpset::FpSet128;
use crate::symmetry::SymParentCache;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IncrFpMode {
    None,
    Plain,
    Sym,
}

#[derive(Clone, Copy)]
struct TraceEntry {
    parent_id: u32,
    tr_ord: u32,
}

pub struct FastInvCheck {
    pub name: String,
    pub op: OpId,
    pub read_vars: u128,
    pub skippable: bool,
    pub conjunct_masks: Vec<(bool, u128)>,
}

pub struct FastBoxInvCheck {
    pub name: String,
    pub expr: HirExpr,
    pub span: Span,
    pub read_vars: u128,
    pub skippable: bool,
    pub compiled_target: Option<(OpId, u16)>,
}

pub struct FastActionProp {
    pub prop: ActionPropCheck,
    pub vars_mask: Option<u128>,
    pub action_primed_vars: u128,
    pub action_stutter_vars: u128,
    pub action_skippable: bool,
    pub statically_reflexive: bool,
}

const PLAIN_FP_SEED: u128 = 0x517c_c1b7_2722_0a95_9e37_79b9_7f4a_7c15;

#[inline]
#[must_use]
pub fn plain_state_fp_from_var_fps(var_fps: &[u128]) -> u128 {
    let mut fp = PLAIN_FP_SEED;
    for (i, &vfp) in var_fps.iter().enumerate() {
        fp ^= plain_var_contrib(i, vfp);
    }
    fp
}

pub struct FastChecks {
    pub invs: Vec<FastInvCheck>,
    pub box_invs: Vec<FastBoxInvCheck>,
    pub init_checks: Vec<(String, HirExpr, Span)>,
    pub action_props: Vec<FastActionProp>,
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
    popped: usize,
    violation: Option<Violation>,
    action_counts: HashMap<String, i64>,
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
    uses_rng: bool,
    init_rng_seed: u64,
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
    depth: AtomicUsize,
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
    if eistla_ir::current_tlc_run_meta().is_none_or(|m| m.user_file.is_none())
        && let Err(msg) = crate::bfs::truncate_user_file(cfg)
    {
        return CheckOutcome::ConfigError(msg);
    }
    let spec = eval.spec();
    let _intern_guard = eistla_ir::InternTableGuard::ensure(runtime.intern());
    let effective_deadlock = cfg.check_deadlock && runtime.cfg().check_deadlock.unwrap_or(true);
    let _meta_guard = eistla_ir::TlcRunMetaGuard::push(eistla_ir::TlcRunMeta::from_run_config(
        cfg,
        effective_deadlock,
    ));

    if runtime.needs_hir_fallback()
        || cfg.dfid_max.is_some()
        || cfg.continue_on_error
        || cfg.dump.is_some()
        || cfg.coverage_mins.is_some()
        || cfg.checkpoint_mins.is_some()
        || cfg.recover_dir.is_some()
    {
        return run_bfs(eval, runtime, cfg);
    }

    let resolved = match resolve_spec_directives_with_ctx(spec, runtime) {
        Ok(r) => r,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };
    let raw_checks = match classify_cfg_checks_with_ctx(spec, runtime.cfg(), runtime) {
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

    if resolved.is_assume_only {
        if !raw_checks.invariants.is_empty()
            || !raw_checks.init_checks.is_empty()
            || !raw_checks.box_invariants.is_empty()
            || !raw_checks.action_props.is_empty()
            || !raw_checks.liveness.is_empty()
        {
            return CheckOutcome::ConfigError(
                "Config file must specify either SPECIFICATION or INIT".to_owned(),
            );
        }
        let stats = CheckStats {
            duration_ms: duration_ms(&start),
            ..CheckStats::default()
        };
        if let Some(violation) = check_postcondition(eval, runtime, &resolved, &stats) {
            return CheckOutcome::Violated(violation, stats);
        }
        return CheckOutcome::Success(stats);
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
    let uses_rng = spec_uses_rng(spec, runtime.op_overrides());
    let fpset = FpSet128::new();

    let (init_level, init_traces, mut states_generated, init_rng_seed) =
        match collect_initial_states_fast(
            fast, &fast_ctx, &resolved, &checks, &fpset, fp_mode, num_vars, uses_rng, &start,
        ) {
            Ok(res) => res,
            Err(outcome) => return *outcome,
        };

    if !resolved.is_assume_only && resolved.next_op.is_none() && resolved.next_expr.is_none() {
        return CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 75,
                message: "No next state actions defined to generate successor states from."
                    .to_owned(),
                trace: Vec::new(),
            },
            CheckStats {
                states_generated,
                distinct_states: fpset.len(),
                queue_left: init_level.num_states(),
                max_depth: 0,
                states_checked: fpset.len(),
                duration_ms: duration_ms(&start),
                ..CheckStats::default()
            },
        );
    }

    let num_workers = cfg.workers.max(1);

    let (max_depth, queue_left) = if init_level.num_states() == 0 || runtime.tlc_exit_requested() {
        (0usize, init_level.num_states())
    } else if num_workers <= 1 {
        let mut trace_table = init_traces;
        match run_bfs_sequential(
            fast,
            &fast_ctx,
            &resolved,
            &checks,
            &fpset,
            check_deadlock,
            uses_rng,
            init_rng_seed,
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
            uses_rng,
            init_rng_seed,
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
    if let Some(meta) = eistla_ir::current_tlc_run_meta() {
        meta.states_generated
            .store(states_generated, Ordering::Relaxed);
    }
    let final_stats = CheckStats {
        states_generated,
        distinct_states: distinct,
        queue_left,
        max_depth,
        states_checked: distinct,
        duration_ms: duration_ms(&start),
        ..CheckStats::default()
    };

    if let Some(violation) = check_postcondition(eval, runtime, &resolved, &final_stats) {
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
pub fn build_fast_inv_checks_with_spec(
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

#[must_use]
pub fn extract_vars_mask(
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

#[must_use]
pub fn compute_action_stutter_masks(
    action_props: &[FastActionProp],
) -> (bool, u64, u64, u128, bool) {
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

fn canonicalize_state_avals_opt<'a>(
    vars: &[AVal<'a>],
    bump: &'a Bump,
    shapes: &eistla_ir::ShapeTable,
    span: eistla_ir::Span,
) -> EvalResult<Option<&'a [AVal<'a>]>> {
    if !vars.iter().any(|v| v.has_lazy_set()) {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(vars.len());
    for &v in vars {
        out.push(if v.has_lazy_set() {
            v.canonicalize_finite_lazy_sets(bump, shapes, span)?
        } else {
            v
        });
    }
    Ok(Some(bump.alloc_slice_copy(&out)))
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
    uses_rng: bool,
    start: &Instant,
) -> Result<(LevelState, Vec<TraceEntry>, u64, u64), Box<CheckOutcome>> {
    let init_bump = Bump::new();
    let keep_bump = Bump::new();
    if !resolved.has_init {
        return Ok((
            LevelState {
                arenas: vec![keep_bump.into_frozen()],
                chunks: Vec::new(),
                chunk_ends: Vec::new(),
                base_trace_id: 0,
                total_states: 0,
            },
            Vec::new(),
            0,
            0,
        ));
    }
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

        let s0 = match canonicalize_state_avals_opt(s0, &init_bump, ctx.shapes(), Span::default()) {
            Ok(Some(v)) => v,
            Ok(None) => s0,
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

        let s0_fp_seed = if uses_rng {
            sip128_aval_slice(s0, ctx.shapes()).unwrap_or(0)
        } else {
            0
        };

        let make_init_trace = || {
            vec![TraceState {
                action_label: "Initial predicate".to_owned(),
                state: aval_slice_to_state(s0, ctx.shapes()),
            }]
        };

        {
            struct FastInitTraceProvider<'a> {
                s0: &'a [AVal<'a>],
                shapes: &'a eistla_ir::ShapeTable,
            }
            impl eistla_ir::TlcTraceProvider for FastInitTraceProvider<'_> {
                fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
                    Ok(vec![TraceState {
                        action_label: "Initial predicate".to_owned(),
                        state: aval_slice_to_state(self.s0, self.shapes),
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
            let init_prov = FastInitTraceProvider {
                s0,
                shapes: ctx.shapes(),
            };
            let _init_trace = eistla_ir::TlcTraceGuard::push(&init_prov);
            let mut init_cache = cache_storage.session(&init_bump);
            let _inv_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: i64::try_from(fpset.len().saturating_add(1)).unwrap_or(i64::MAX),
                queue: i64::try_from(trace_table.len().saturating_add(1)).unwrap_or(i64::MAX),
                rng_state: Some(crate::eval::mix_state_rng_seed(
                    ctx.runtime().rng_seed(),
                    s0_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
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

            if !resolved.constraints.is_empty() || resolved.type_constraint.is_some() {
                match eval_all_state_constraints_fast(
                    fast,
                    ctx,
                    &init_bump,
                    Some(&mut init_cache),
                    resolved,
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

    let init_rng_seed = if uses_rng {
        ctx.runtime().rng_state_snapshot()
    } else {
        0
    };
    let init_res = if uses_rng {
        // Materialize all initial states before running `process_init` so any unscoped
        // work (`VIEW` in `compute_state_fp_fast`) cannot advance `RuntimeContextInner::rng_state`
        // between `Init` yields, matching `bfs.rs::collect_initial_states` and
        // `reconstruct_trace_fast`'s `InitReplayRngGuard`.
        let mut buffered_inits: Vec<(u64, u64)> = Vec::new();
        let mut buffered_count: usize = 0;
        let gen_res = {
            let _init_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: 0,
                queue: 0,
                rng_state: None,
            });
            let mut buffer_init = |s0: &[AVal<'_>]| -> EvalResult<bool> {
                debug_assert_eq!(s0.len(), num_vars);
                buffered_inits.extend(s0.iter().map(|v| v.raw_parts()));
                buffered_count += 1;
                Ok(true)
            };
            if let Some(init_op) = resolved.init_op {
                fast.generate_init_fast(ctx, &init_bump, init_op, &mut buffer_init)
            } else {
                fast.generate_init_expr_fast(ctx, &init_bump, &resolved.init_expr, &mut buffer_init)
            }
        };
        gen_res.and_then(|()| {
            let _init_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: 0,
                queue: 0,
                rng_state: None,
            });
            let mut row: Vec<AVal<'_>> = Vec::with_capacity(num_vars);
            for i in 0..buffered_count {
                row.clear();
                row.extend(
                    buffered_inits[i * num_vars..(i + 1) * num_vars]
                        .iter()
                        // SAFETY: All non-immortal pointers in `buffered_inits` were allocated
                        // in `init_bump`, which stays alive for all of `collect_initial_states_fast`.
                        .map(|&(h, p)| unsafe { AVal::from_raw_parts(h, p) }),
                );
                if !process_init(&row)? {
                    break;
                }
            }
            Ok(())
        })
    } else {
        let _init_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
        if let Some(init_op) = resolved.init_op {
            fast.generate_init_fast(ctx, &init_bump, init_op, &mut process_init)
        } else {
            fast.generate_init_expr_fast(ctx, &init_bump, &resolved.init_expr, &mut process_init)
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
        init_rng_seed,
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
    uses_rng: bool,
    init_rng_seed: u64,
    fp_mode: IncrFpMode,
    num_vars: usize,
    memo0_slot_deps: &[(bool, u128)],
    l2_enabled: bool,
    mut level: LevelState,
    trace_table: &mut Vec<TraceEntry>,
    states_generated: &mut u64,
    start: &Instant,
) -> Result<(usize, usize), Box<CheckOutcome>> {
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
        if ctx.runtime().tlc_exit_requested() {
            return Ok((max_depth, level.num_states()));
        }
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
            popped: 0,
            violation: None,
            action_counts: HashMap::new(),
        };

        let n_states = level.num_states();
        expand_range_fast(
            fast,
            ctx,
            resolved,
            checks,
            fpset,
            check_deadlock,
            uses_rng,
            init_rng_seed,
            fp_mode,
            num_vars,
            &ctx.spec().module_names,
            &level,
            trace_table,
            max_depth,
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
        if !out.action_counts.is_empty()
            && let Some(meta) = eistla_ir::current_tlc_run_meta()
        {
            meta.record_actions(&out.action_counts);
        }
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
                    ..CheckStats::default()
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
        if ctx.runtime().tlc_exit_requested() {
            let unpopped = n_states.saturating_sub(out.popped);
            return Ok((max_depth, unpopped + next_count));
        }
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

    Ok((max_depth, 0))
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
    let depth = shared.depth.load(Ordering::Acquire);
    if let Some(level) = level_guard.as_ref() {
        let total = level.num_states();
        let chunk = (total / (num_workers * 8)).clamp(1, 64);
        loop {
            if shared.abort.load(Ordering::Relaxed)
                || shared.ctx.runtime().tlc_exit_requested()
                || out.violation.is_some()
            {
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
                shared.uses_rng,
                shared.init_rng_seed,
                shared.fp_mode,
                shared.num_vars,
                shared.module_names,
                level,
                &traces_guard,
                depth,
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
    uses_rng: bool,
    init_rng_seed: u64,
    fp_mode: IncrFpMode,
    num_vars: usize,
    num_workers: usize,
    memo0_slot_deps: &[(bool, u128)],
    l2_enabled: bool,
    init_level: LevelState,
    init_traces: Vec<TraceEntry>,
    states_generated: &mut u64,
    start: &Instant,
) -> Result<(usize, usize), Box<CheckOutcome>> {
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
            popped: 0,
            violation: None,
            action_counts: HashMap::new(),
        }));
    }

    let shared = SharedBfs {
        fast,
        ctx,
        resolved,
        checks,
        fpset,
        check_deadlock,
        uses_rng,
        init_rng_seed,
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
        depth: AtomicUsize::new(0),
        level: RwLock::new(Some(init_level)),
        trace_table: RwLock::new(init_traces),
        slots,
    };

    let panic_payload: Mutex<Option<Box<dyn std::any::Any + Send>>> = Mutex::new(None);
    let run_meta = eistla_ir::current_tlc_run_meta();
    let worker_loop = |worker_id: usize| {
        let _meta_guard = run_meta.clone().map(eistla_ir::TlcRunMetaGuard::push);
        let _intern_guard = eistla_ir::InternTableGuard::ensure(shared.ctx.intern());
        let _reg_guard = crate::eval::TlcWorkerRegGuard::enter(HashMap::new());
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
    let mut queue_left = 0usize;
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
            if let Err(err) = std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || worker_fn(wid))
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
                        ..CheckStats::default()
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

        let mut coord_regs: HashMap<i64, Value> = HashMap::new();
        loop {
            let level_states = {
                let guard = shared.level.read().expect("level RwLock poisoned");
                guard.as_ref().map_or(0, LevelState::num_states)
            };
            if level_states == 0 || ctx.runtime().tlc_exit_requested() {
                queue_left = level_states;
                shared.done.store(true, Ordering::Release);
                workers_at_start.active = false;
                shared.gate_start.wait();
                break;
            }

            shared.depth.store(max_depth, Ordering::Release);
            shared.cursor.store(0, Ordering::Release);
            shared.abort.store(false, Ordering::Release);
            workers_at_start.active = false;
            shared.gate_start.wait();

            // Coordinator acts as worker 0 as well.
            let reg_guard = crate::eval::TlcWorkerRegGuard::enter(std::mem::take(&mut coord_regs));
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
            coord_regs = reg_guard.finish();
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
            let prev_level_states = prev_level.num_states();
            reclaim_pool.extend(prev_level.arenas);
            reclaim_chunks.extend(prev_level.chunks.into_iter().map(LevelChunk::cleared));

            let mut first_violation: Option<Violation> = None;
            let mut total_next_states = 0usize;
            let mut total_popped = 0usize;
            for slot_mux in &shared.slots {
                let mut s = slot_mux.lock().expect("slot mutex poisoned");
                *states_generated += s.generated;
                total_popped += s.popped;
                s.popped = 0;
                total_next_states += s.next_traces.len();
                if !s.action_counts.is_empty()
                    && let Some(meta) = eistla_ir::current_tlc_run_meta()
                {
                    meta.record_actions(&s.action_counts);
                    s.action_counts.clear();
                }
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
                        ..CheckStats::default()
                    },
                )));
                shared.done.store(true, Ordering::Release);
                workers_at_start.active = false;
                shared.gate_start.wait();
                break;
            }

            if ctx.runtime().tlc_exit_requested() {
                if total_next_states > 0 {
                    max_depth += 1;
                }
                queue_left = prev_level_states.saturating_sub(total_popped) + total_next_states;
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
    Ok((max_depth, queue_left))
}

struct FastReplayTraceProvider<'a> {
    trace: &'a [TraceState],
    incoming: Option<eistla_ir::TlcActionInfo>,
}

impl eistla_ir::TlcTraceProvider for FastReplayTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        Ok(self.trace.to_vec())
    }

    fn current_action(&self, primed: bool) -> Option<eistla_ir::TlcActionInfo> {
        if primed { None } else { self.incoming.clone() }
    }

    fn behavior_actions(&self) -> Option<Vec<(String, i64)>> {
        Some(tally_trace_actions(self.trace))
    }
}

fn tally_trace_actions(trace: &[TraceState]) -> Vec<(String, i64)> {
    let mut counts: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    for step in trace {
        if step.action_label != "Initial predicate" {
            let name = step
                .action_label
                .trim_start_matches('<')
                .split(" line ")
                .next()
                .unwrap_or(&step.action_label)
                .trim_end_matches('>');
            if !name.is_empty() {
                *counts.entry(name.to_owned()).or_insert(0) += 1;
            }
        }
    }
    counts.into_iter().collect()
}

struct FastBfsTraceProvider<'a> {
    fast: &'a dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'a>,
    resolved: &'a ResolvedSpec,
    trace_table: &'a [TraceEntry],
    parent_sid: u32,
    uses_rng: bool,
    init_rng_seed: u64,
    extra_child: Option<(String, &'a [AVal<'a>])>,
    incoming: Option<eistla_ir::TlcActionInfo>,
    outgoing: Option<eistla_ir::TlcActionInfo>,
}

impl eistla_ir::TlcTraceProvider for FastBfsTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        let mut tr = reconstruct_trace_fast(
            self.fast,
            self.ctx,
            self.resolved,
            self.trace_table,
            self.parent_sid,
            self.uses_rng,
            self.init_rng_seed,
        );
        if let Some((lbl, vars)) = &self.extra_child {
            tr.push(TraceState {
                action_label: lbl.clone(),
                state: aval_slice_to_state(vars, self.ctx.shapes()),
            });
        }
        Ok(tr)
    }

    fn current_action(&self, primed: bool) -> Option<eistla_ir::TlcActionInfo> {
        if primed {
            self.outgoing.clone()
        } else if self.incoming.is_some() {
            self.incoming.clone()
        } else if self
            .trace_table
            .get(self.parent_sid as usize)
            .is_some_and(|e| e.parent_id == u32::MAX)
        {
            Some(eistla_ir::TlcActionInfo {
                name: "Initial predicate".to_owned(),
                span: None,
                context: None,
            })
        } else {
            let tr = self.current_trace().ok()?;
            let lbl = tr.last()?.action_label.as_str();
            let name = lbl
                .trim_start_matches('<')
                .split(|c: char| c.is_whitespace() || c == '>')
                .next()
                .unwrap_or(lbl)
                .to_owned();
            Some(eistla_ir::TlcActionInfo {
                name,
                span: None,
                context: None,
            })
        }
    }

    fn behavior_actions(&self) -> Option<Vec<(String, i64)>> {
        let tr = self.current_trace().ok()?;
        Some(tally_trace_actions(&tr))
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn expand_range_fast(
    fast: &dyn FastSpecEvaluator,
    ctx: &FastEvalCtx<'_>,
    resolved: &ResolvedSpec,
    checks: &FastChecks,
    fpset: &FpSet128,
    check_deadlock: bool,
    uses_rng: bool,
    init_rng_seed: u64,
    fp_mode: IncrFpMode,
    num_vars: usize,
    module_names: &[String],
    level: &LevelState,
    trace_table: &[TraceEntry],
    depth: usize,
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

    let total_level_states = level.num_states();
    let next_lvl = i64::try_from(depth + 1).unwrap_or(i64::MAX);
    for idx in range {
        if abort.load(Ordering::Relaxed)
            || ctx.runtime().tlc_exit_requested()
            || out.violation.is_some()
        {
            break;
        }
        out.popped += 1;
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

        let parent_fp_seed = if uses_rng {
            sip128_aval_slice(cur, ctx.shapes()).unwrap_or(0)
        } else {
            0
        };
        let _next_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: next_lvl,
            diameter: next_lvl,
            distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
            queue: i64::try_from(total_level_states.saturating_sub(idx + 1)).unwrap_or(i64::MAX),
            rng_state: Some(crate::eval::mix_state_rng_seed(
                ctx.runtime().rng_seed(),
                parent_fp_seed,
                0,
            )),
        });

        let mut tr_ord: u32 = 0;
        let mut any_valid_transition = false;

        let next_trace_prov = FastBfsTraceProvider {
            fast,
            ctx,
            resolved,
            trace_table,
            parent_sid: parent_tid,
            uses_rng,
            init_rng_seed,
            extra_child: None,
            incoming: None,
            outgoing: None,
        };
        let _next_trace_guard = eistla_ir::TlcTraceGuard::push(&next_trace_prov);

        let mut pending_inv_err: Option<Violation> = None;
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
                    if let Some(mut first_v) = pending_inv_err.take() {
                        if !checks.invs.is_empty() || !checks.box_invs.is_empty() {
                            let mut inv_cache = child_cache_storage.session(scratch);
                            if let Some(second_v) = check_fast_invariants(
                                fast,
                                ctx,
                                scratch,
                                &mut inv_cache,
                                &checks.invs,
                                &checks.box_invs,
                                next_vars,
                                u128::MAX,
                                false,
                                Vec::new,
                            ) && is_inv_type_err_violation(&second_v)
                            {
                                if let Violation::EvalFailure { exit_code, .. } = &mut first_v {
                                    *exit_code = 75;
                                }
                                out.violation = Some(first_v);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                        pending_inv_err = Some(first_v);
                        return Ok(true);
                    }
                    let child_fp_seed = if uses_rng {
                        sip128_aval_slice(next_vars, ctx.shapes()).unwrap_or(0)
                    } else {
                        0
                    };
                    let _child_scope =
                        crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                            level: next_lvl,
                            diameter: next_lvl.saturating_add(1),
                            distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
                            queue: i64::try_from(
                                total_level_states.saturating_sub(idx + 1) + out.next_traces.len(),
                            )
                            .unwrap_or(i64::MAX),
                            rng_state: Some(crate::eval::mix_state_rng_seed(
                                ctx.runtime().rng_seed(),
                                child_fp_seed,
                                0xA5A5_5A5A_u64,
                            )),
                        });
                    let cur_ord = tr_ord;
                    tr_ord = tr_ord.checked_add(1).expect("transition ordinal fits u32");
                    any_valid_transition = true;

                    let make_last_trace = || {
                        let mut trace = reconstruct_trace_fast(
                            fast,
                            ctx,
                            resolved,
                            trace_table,
                            parent_tid,
                            uses_rng,
                            init_rng_seed,
                        );
                        trace.push(TraceState {
                            action_label: format_action_label(act_name, act_span, module_names),
                            state: aval_slice_to_state(next_vars, ctx.shapes()),
                        });
                        trace
                    };
                    let next_vars = match canonicalize_state_avals_opt(
                        next_vars,
                        scratch,
                        ctx.shapes(),
                        Span::default(),
                    ) {
                        Ok(Some(v)) => v,
                        Ok(None) => next_vars,
                        Err(err) => {
                            if ctx.runtime().tlc_exit_requested() {
                                return Ok(false);
                            }
                            out.violation =
                                Some(eval_err_to_violation(&err, 75, false, make_last_trace()));
                            abort.store(true, Ordering::Release);
                            return Ok(false);
                        }
                    };
                    let tr_action = eistla_ir::TlcActionInfo {
                        name: act_name.unwrap_or_default().to_owned(),
                        span: act_span,
                        context: None,
                    };
                    let action_trace_prov = FastBfsTraceProvider {
                        fast,
                        ctx,
                        resolved,
                        trace_table,
                        parent_sid: parent_tid,
                        uses_rng,
                        init_rng_seed,
                        extra_child: None,
                        incoming: None,
                        outgoing: Some(tr_action.clone()),
                    };
                    let _action_trace_guard = eistla_ir::TlcTraceGuard::push(&action_trace_prov);

                    let has_constraints = !resolved.action_constraints.is_empty()
                        || !resolved.constraints.is_empty()
                        || resolved.type_constraint.is_some();
                    let skip_all_props = checks.action_props.is_empty()
                        || (all_props_skippable
                            && (stutter_ok_mask & all_props_stutter_mask)
                                == all_props_stutter_mask
                            && (all_props_primed_union & changed_vars) == 0);

                    out.generated += 1;
                    if resolved.postcondition.is_some() {
                        let key = act_name.unwrap_or("Next");
                        *out.action_counts.entry(key.to_owned()).or_insert(0) += 1;
                    }
                    if has_constraints {
                        let mut in_model = true;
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
                                Ok(false) => in_model = false,
                                Err(err) => {
                                    if ctx.runtime().tlc_exit_requested() {
                                        return Ok(false);
                                    }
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
                        if in_model
                            && (!resolved.constraints.is_empty()
                                || resolved.type_constraint.is_some())
                        {
                            let mut c_cache = child_cache_storage.session(scratch);
                            match eval_all_state_constraints_fast(
                                fast,
                                ctx,
                                scratch,
                                Some(&mut c_cache),
                                resolved,
                                next_vars,
                            ) {
                                Ok(true) => {}
                                Ok(false) => in_model = false,
                                Err(err) => {
                                    if ctx.runtime().tlc_exit_requested() {
                                        return Ok(false);
                                    }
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
                        if !in_model {
                            if !checks.invs.is_empty() || !checks.box_invs.is_empty() {
                                let child_lbl =
                                    format_action_label(act_name, act_span, module_names);
                                let child_trace_prov = FastBfsTraceProvider {
                                    fast,
                                    ctx,
                                    resolved,
                                    trace_table,
                                    parent_sid: parent_tid,
                                    uses_rng,
                                    init_rng_seed,
                                    extra_child: Some((child_lbl, next_vars)),
                                    incoming: Some(tr_action.clone()),
                                    outgoing: None,
                                };
                                let _child_trace_guard =
                                    eistla_ir::TlcTraceGuard::push(&child_trace_prov);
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
                                    if ctx.runtime().tlc_exit_requested() {
                                        return Ok(false);
                                    }
                                    if is_inv_type_err_violation(&violation) {
                                        pending_inv_err = Some(violation);
                                        return Ok(true);
                                    }
                                    out.violation = Some(violation);
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                            if !skip_all_props
                                && let Some(violation) = check_fast_action_props(
                                    fast,
                                    ctx,
                                    scratch,
                                    a_cache.as_mut(),
                                    &checks.action_props,
                                    cur,
                                    next_vars,
                                    changed_vars,
                                    &mut stutter_ok_mask,
                                    &mut stutter_bad_mask,
                                    make_last_trace,
                                )
                            {
                                if ctx.runtime().tlc_exit_requested() {
                                    return Ok(false);
                                }
                                out.violation = Some(violation);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                            return Ok(true);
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
                                        if ctx.runtime().tlc_exit_requested() {
                                            return Ok(false);
                                        }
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
                                if ctx.runtime().tlc_exit_requested() {
                                    return Ok(false);
                                }
                                out.violation =
                                    Some(eval_err_to_violation(&err, 75, false, make_last_trace()));
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                    };

                    let mut is_dup = false;
                    if fp != 0 {
                        #[allow(clippy::cast_possible_truncation)]
                        let dslot = ((fp as usize) ^ ((fp >> 64) as usize)) & 8191;
                        let bucket = &mut dup_cache[dslot];
                        if bucket[0] == fp || bucket[1] == fp || bucket[2] == fp || bucket[3] == fp
                        {
                            is_dup = true;
                        } else {
                            bucket[dup_way & 3] = fp;
                            dup_way = dup_way.wrapping_add(1);
                        }
                    }

                    let is_new = !is_dup && fpset.insert(fp);
                    if is_new {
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
                        if !checks.invs.is_empty() || !checks.box_invs.is_empty() {
                            let child_lbl = format_action_label(act_name, act_span, module_names);
                            let child_trace_prov = FastBfsTraceProvider {
                                fast,
                                ctx,
                                resolved,
                                trace_table,
                                parent_sid: parent_tid,
                                uses_rng,
                                init_rng_seed,
                                extra_child: Some((child_lbl, next_vars)),
                                incoming: Some(tr_action.clone()),
                                outgoing: None,
                            };
                            let _child_trace_guard =
                                eistla_ir::TlcTraceGuard::push(&child_trace_prov);
                            let _inv_scope =
                                crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                                    level: next_lvl,
                                    diameter: next_lvl.saturating_add(1),
                                    distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
                                    queue: i64::try_from(
                                        total_level_states.saturating_sub(idx + 1)
                                            + out.next_traces.len(),
                                    )
                                    .unwrap_or(i64::MAX),
                                    rng_state: Some(crate::eval::mix_state_rng_seed(
                                        ctx.runtime().rng_seed(),
                                        child_fp_seed,
                                        0xA5A5_5A5A_u64,
                                    )),
                                });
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
                                if ctx.runtime().tlc_exit_requested() {
                                    return Ok(false);
                                }
                                if is_inv_type_err_violation(&violation) {
                                    pending_inv_err = Some(violation);
                                    return Ok(true);
                                }
                                out.violation = Some(violation);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                    }

                    if !skip_all_props
                        && let Some(violation) = check_fast_action_props(
                            fast,
                            ctx,
                            scratch,
                            a_cache.as_mut(),
                            &checks.action_props,
                            cur,
                            next_vars,
                            changed_vars,
                            &mut stutter_ok_mask,
                            &mut stutter_bad_mask,
                            make_last_trace,
                        )
                    {
                        if ctx.runtime().tlc_exit_requested() {
                            return Ok(false);
                        }
                        out.violation = Some(violation);
                        abort.store(true, Ordering::Release);
                        return Ok(false);
                    }

                    if is_new {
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
                fast.generate_next_expr_fast(ctx, scratch, &mut p_cache, next_expr, cur, &mut emit)
            } else {
                Ok(())
            }
        };

        if out.violation.is_some() {
            break;
        }
        if let Some(mut v) = pending_inv_err.take() {
            if !ctx.runtime().tlc_exit_requested() {
                if let Err(ref err) = next_res
                    && let Violation::EvalFailure { exit_code, .. } = &mut v
                {
                    *exit_code = crate::bfs::next_eval_err_code(err);
                }
                out.violation = Some(v);
                abort.store(true, Ordering::Release);
                break;
            }
            continue;
        }
        if let Err(err) = next_res
            && !ctx.runtime().tlc_exit_requested()
        {
            let trace = reconstruct_trace_fast(
                fast,
                ctx,
                resolved,
                trace_table,
                parent_tid,
                uses_rng,
                init_rng_seed,
            );
            let code = crate::bfs::next_eval_err_code(&err);
            out.violation = Some(eval_err_to_violation(&err, code, false, trace));
            abort.store(true, Ordering::Release);
            break;
        }
        if !any_valid_transition
            && check_deadlock
            && !abort.load(Ordering::Relaxed)
            && !ctx.runtime().tlc_exit_requested()
        {
            let term_res: EvalResult<bool> = if let Some(term_op) = resolved.terminal {
                let span = ctx.spec().op(term_op).span;
                match fast.eval_op_fast(ctx, scratch, None, term_op, cur, None, false, &[]) {
                    Ok(val) => val.as_bool(span).map_err(|err| {
                        if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                            EvalError::new(
                                EvalErrorKind::TypeError {
                                    message: "TERMINAL must evaluate to BOOLEAN".to_owned(),
                                },
                                span,
                            )
                        } else {
                            err
                        }
                    }),
                    Err(err) => Err(err),
                }
            } else {
                Ok(false)
            };
            match term_res {
                Ok(true) => {}
                Ok(false) => {
                    let trace = reconstruct_trace_fast(
                        fast,
                        ctx,
                        resolved,
                        trace_table,
                        parent_tid,
                        uses_rng,
                        init_rng_seed,
                    );
                    out.violation = Some(Violation::Deadlock { trace });
                    abort.store(true, Ordering::Release);
                    break;
                }
                Err(err) => {
                    let trace = reconstruct_trace_fast(
                        fast,
                        ctx,
                        resolved,
                        trace_table,
                        parent_tid,
                        uses_rng,
                        init_rng_seed,
                    );
                    out.violation = Some(eval_err_to_violation(&err, 75, false, trace));
                    abort.store(true, Ordering::Release);
                    break;
                }
            }
        }
    }
}

/// Evaluates `CONSTRAINT` and `TYPE_CONSTRAINT` directives on `state` using [`AVal`].
///
/// # Errors
///
/// Returns [`EvalError`] if evaluation fails or returns a non-boolean.
pub fn eval_all_state_constraints_fast<'a>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut cache: Option<&mut StateCache<'_, 'a>>,
    resolved: &ResolvedSpec,
    state: &[AVal<'a>],
) -> EvalResult<bool> {
    if !eval_constraints_fast(
        fast,
        ctx,
        bump,
        cache.as_deref_mut(),
        &resolved.constraints,
        state,
    )? {
        return Ok(false);
    }
    if let Some(tc_op) = resolved.type_constraint {
        let span = ctx.spec().op(tc_op).span;
        let val = fast.eval_op_fast(ctx, bump, cache, tc_op, state, None, false, &[])?;
        let ok = val.as_bool(span).map_err(|err| {
            if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "TYPE_CONSTRAINT must evaluate to BOOLEAN".to_owned(),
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

/// Evaluates `ACTION_CONSTRAINT` directives on `(cur, next)` using [`AVal`].
///
/// # Errors
///
/// Returns [`EvalError`] if evaluation fails or returns a non-boolean.
pub fn eval_action_constraints_fast<'a>(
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
            if !cur[v].tla_expr_eq(next[v], ctx.shapes(), span)? {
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
    v_cur.tla_expr_eq(
        v_nxt,
        ctx.shapes(),
        prop.prop.vars.span().unwrap_or_default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn check_fast_action_props<'a, F>(
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    bump: &'a Bump,
    mut action_cache: Option<&mut StateCache<'_, 'a>>,
    action_props: &[FastActionProp],
    cur: &[AVal<'a>],
    next_vars: &[AVal<'a>],
    changed_vars: u128,
    stutter_ok_mask: &mut u64,
    stutter_bad_mask: &mut u64,
    make_trace: F,
) -> Option<Violation>
where
    F: FnOnce() -> Vec<TraceState>,
{
    for (pi, prop) in action_props.iter().enumerate() {
        if pi < 64 && prop.action_skippable && (prop.action_primed_vars & changed_vars) == 0 {
            let bit = 1u64 << pi;
            if (*stutter_ok_mask & bit) != 0 {
                continue;
            }
            if (*stutter_bad_mask & bit) == 0 {
                let ok = matches!(
                    eval_action_only_fast(
                        fast,
                        ctx,
                        bump,
                        action_cache.as_deref_mut(),
                        prop,
                        cur,
                        cur,
                    ),
                    Ok(true)
                );
                if ok {
                    *stutter_ok_mask |= bit;
                    continue;
                }
                *stutter_bad_mask |= bit;
            }
        }
        match eval_box_action_fast(
            fast,
            ctx,
            bump,
            action_cache.as_deref_mut(),
            prop,
            cur,
            next_vars,
        ) {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::ActionProperty {
                    label: prop.prop.display_label.clone(),
                    span: prop.prop.span,
                    in_init: false,
                    trace: make_trace(),
                });
            }
            Err(err) => {
                let code = crate::bfs::action_prop_eval_err_code(&err);
                return Some(eval_err_to_violation(&err, code, false, make_trace()));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub fn check_fast_invariants<'a, F>(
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
    uses_rng: bool,
    init_rng_seed: u64,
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

    // Clear any outer trace provider so `Init` replay sees `current_tlc_trace() == None`
    // and falls back to `current_tlc_init_state()`, and restore it on return.
    let _clear_trace = eistla_ir::TlcTraceGuard::clear();
    let _suppress_print = eistla_ir::TlcPrintSuppressGuard::push();

    let keep_init = Bump::new();
    let init_replay_bump = Bump::new();
    let mut cur_raw: Vec<(u64, u64)> = Vec::with_capacity(num_vars);
    let target_init_ord = chain[0].tr_ord;
    let mut ord = 0u32;

    {
        let _replay_rng = uses_rng.then(|| InitReplayRngGuard::push(init_rng_seed));
        let _init_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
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
            let _ = fast.generate_init_expr_fast(
                ctx,
                &init_replay_bump,
                &resolved.init_expr,
                &mut pick_init,
            );
        }
    }

    let mut cur_arena = keep_init.into_frozen();
    let counts = fast.memo_counts();
    let mut replay_cache = StateCacheStorage::new(counts.0, counts.1, counts.2);

    for (step_idx, step) in chain[1..].iter().enumerate() {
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
        let mut matched_next: Option<TraceState> = None;

        {
            let step_lvl = i64::try_from(step_idx + 1).unwrap_or(i64::MAX);
            let incoming_name = trace.last().map_or_else(String::new, |ts| {
                ts.action_label
                    .split(" line ")
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_owned()
            });
            let replay_prov = FastReplayTraceProvider {
                trace: &trace,
                incoming: (!incoming_name.is_empty()).then_some(eistla_ir::TlcActionInfo {
                    name: incoming_name,
                    span: None,
                    context: None,
                }),
            };
            let _replay_trace_guard = eistla_ir::TlcTraceGuard::push(&replay_prov);
            let step_fp_seed = if uses_rng {
                sip128_aval_slice(&cur_vals, ctx.shapes()).unwrap_or(0)
            } else {
                0
            };
            let _step_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: step_lvl,
                diameter: step_lvl,
                distinct: 0,
                queue: 0,
                rng_state: Some(crate::eval::mix_state_rng_seed(
                    ctx.runtime().rng_seed(),
                    step_fp_seed,
                    0,
                )),
            });
            let mut r_cache = replay_cache.session(&step_bump);
            let mut pick_next = |next_vars: &[AVal<'_>],
                                 _changed: u128,
                                 act_name: Option<&str>,
                                 act_span: Option<Span>|
             -> EvalResult<bool> {
                let cur_ord = t_ord;
                t_ord += 1;
                if cur_ord == target_ord {
                    matched_next = Some(TraceState {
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
                let _ = fast.generate_next_expr_fast(
                    ctx,
                    &step_bump,
                    &mut r_cache,
                    next_expr,
                    &cur_vals,
                    &mut pick_next,
                );
            }
        }

        if let Some(ts) = matched_next {
            trace.push(ts);
        }
        cur_raw = next_raw;
        drop(cur_vals);
        cur_arena = next_keep.into_frozen();
    }
    drop(cur_arena);

    trace
}

/// Computes a canonical 128-bit fingerprint for an [`AVal`] slice.
///
/// # Errors
///
/// Returns [`EvalError`] if any element contains an unenumerable infinite set or fails fingerprinting.
#[inline]
pub fn sip128_aval_slice(vars: &[AVal<'_>], shapes: &eistla_ir::ShapeTable) -> EvalResult<u128> {
    let values: Vec<eistla_ir::Value> = vars.iter().map(|v| v.to_value(shapes)).collect();
    fingerprint128_values(&values)
}

#[cold]
#[must_use]
pub fn aval_slice_to_state(vars: &[AVal<'_>], shapes: &eistla_ir::ShapeTable) -> State {
    let values: Vec<eistla_ir::Value> = vars.iter().map(|v| v.to_value(shapes)).collect();
    State(values.into_boxed_slice())
}

#[must_use]
pub fn compute_memo0_slot_deps(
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
                overridable: name == "Helper",
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            })
            .collect();
        let spec = Arc::new(CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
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
            theorem_ops: Vec::new(),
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
