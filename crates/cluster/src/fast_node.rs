//! Native AOT fast-arena distributed Stern-Dill BFS engine.
//!
//! Uses [`FastEvalCtx`], per-worker [`Bump`] arenas, [`StateCacheStorage`],
//! [`eval_inv_masked_fast`]/[`check_fast_invariants`], [`check_fast_action_props`]
//! (with compiled `[][A]_v`), and incremental fingerprinting with automatic
//! `cluster_canonical_fp128` fallback for dynamic interned text or lazy sets.

use std::collections::{HashMap, HashSet};
use std::net::TcpListener as StdTcpListener;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use eistla_ir::{
    AVal, Bump, CheckOutcome, EvalContext, EvalError, EvalErrorKind, EvalResult, RunConfig,
    RunMode, SpecEvaluator, State, TlcActionInfo, TlcRunMeta, TlcRunMetaGuard, TlcScopeGuard,
    TlcScopeState, TlcTraceGuard, TlcWorkerRegGuard, TraceState, Violation,
    classify_cfg_checks_with_ctx, current_thread_tlc_exit_epoch, current_tlc_run_meta,
    eval_constant_checks, fingerprint128_aval_nosym, mix_state_rng_seed,
};
use eistla_runtime::bfs::{
    constraint_err_code, format_action_label, is_inv_type_err_violation, next_eval_err_code,
    truncate_user_file,
};
use eistla_runtime::eval::{
    RuntimeContext, compute_op_action_primed_vars, compute_op_read_vars, compute_side_effect_ops,
    expr_action_primed_vars_mask, expr_action_stutter_dep_vars_mask, expr_all_read_vars_mask,
    expr_has_side_effect, expr_is_provably_reflexive_on_stutter, expr_read_vars_mask,
    spec_uses_random_element,
};
use eistla_runtime::fast_bfs::{
    FastActionProp, FastBoxInvCheck, FastChecks, IncrFpMode, aval_slice_to_state,
    build_fast_inv_checks_with_spec, check_fast_action_props, check_fast_invariants,
    eval_action_constraints_fast, eval_all_state_constraints_fast, extract_vars_mask,
    plain_state_fp_from_var_fps, sip128_aval_slice,
};
use eistla_runtime::fast_ctx::{
    FastBackedSpecEvaluator, FastEvalCtx, FastSpecEvaluator, StateCache, StateCacheStorage,
};
use eistla_runtime::symmetry::SymParentCache;
use tokio::net::TcpListener as TokioTcpListener;
use tonic::transport::Channel;

use crate::codec::{check_state_encodable_with_lazy_fallback, encode_state_with_ctx_opt};
use crate::node::{
    ClusterInitTraceProvider, ClusterPlan, ClusterRunOptions, ClusterTraceProvider,
    DispatchOutcome, INIT_LABEL, InFlightWorkGuard, OutboundSenderVec, OutgoingItem, PendingInvErr,
    PreExitCandidate, QueuedState, SharedNodeState, SnapshotEvalContext, StepExitGuard,
    StepRegFlushGuard, TransitionControl, broadcast_tlc_registers, build_cluster_plan,
    canonicalize_state_lazy_sets, check_assumes, check_pre_exit_invariants,
    claim_and_broadcast_violation, cluster_canonical_fp128, coordinator_quiescence_loop,
    dispatch_successor_visited_only, drain_and_restore_pending_registers, eval_error_to_violation,
    finalize_outcome, flush_dirty_registers, handshake_all_peers, is_remote_candidate_inv_checked,
    is_remote_candidate_visited, is_state_inv_checked_before_dispatch, maybe_broadcast_fatal_error,
    owner_for_fp, reconstruct_trace_sync, report_lazy_transition_violation,
    report_transition_error, reset_local_violation_raised, route_remote_state,
    run_cluster_with_listener, send_remote_init_states_sync, spawn_cluster_server,
    spawn_peer_writers, strip_scheme, take_local_violation_raised, trigger_cluster_exit,
};
use crate::proto::cluster_service_client::ClusterServiceClient;

/// Runs native AOT distributed cluster model checking using `fast` when possible,
/// automatically delegating unsupported modes (`-simulate`, liveness, `-continue`,
/// `-coverage`, `-dump`, `RandomElement`, or `needs_hir_fallback`) to [`run_cluster`].
pub fn run_fast_cluster(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    runtime: &RuntimeContext,
    cfg: &RunConfig,
) -> CheckOutcome {
    run_fast_cluster_with_options(eval, fast, runtime, cfg, ClusterRunOptions::default())
}

/// Runs native AOT distributed cluster model checking with explicit [`ClusterRunOptions`].
pub fn run_fast_cluster_with_options(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    runtime: &RuntimeContext,
    cfg: &RunConfig,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let Some(cluster_cfg) = cfg.cluster.as_ref() else {
        return CheckOutcome::ConfigError("Missing cluster configuration".to_owned());
    };
    if cluster_cfg.node_id >= cluster_cfg.nodes.len() {
        return CheckOutcome::ConfigError(format!(
            "Invalid cluster node_id {} for {} nodes",
            cluster_cfg.node_id,
            cluster_cfg.nodes.len()
        ));
    }
    let bind_addr = strip_scheme(&cluster_cfg.nodes[cluster_cfg.node_id]);
    let listener = match StdTcpListener::bind(bind_addr) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to bind cluster listener at {bind_addr}: {e}"
            ));
        }
    };
    run_fast_cluster_with_listener(eval, fast, runtime, cfg, listener, opts)
}

/// Runs native AOT distributed cluster model checking using a pre-bound TCP listener.
///
/// # Panics
///
/// Panics if the OS refuses to spawn a cluster runtime or worker thread.
#[allow(clippy::too_many_lines)]
pub fn run_fast_cluster_with_listener(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    runtime: &RuntimeContext,
    cfg: &RunConfig,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    if current_tlc_run_meta().is_none_or(|m| m.user_file.is_none())
        && cfg.cluster.as_ref().is_none_or(|c| c.node_id == 0)
        && let Err(msg) = truncate_user_file(cfg)
    {
        return CheckOutcome::ConfigError(msg);
    }

    let spec = eval.spec();
    let effective_deadlock = cfg.check_deadlock && runtime.cfg().check_deadlock.unwrap_or(true);
    let run_meta = TlcRunMeta::from_run_config(cfg, effective_deadlock);
    let _meta_guard = TlcRunMetaGuard::push(run_meta.clone());
    let _intern_guard = eistla_ir::InternTableGuard::ensure(runtime.intern());

    let needs_fallback = runtime.needs_hir_fallback()
        || cfg.dfid_max.is_some()
        || cfg.checkpoint_mins.is_some()
        || cfg.recover_dir.is_some()
        || !matches!(cfg.mode, RunMode::Check)
        || cfg.continue_on_error
        || cfg.dump.is_some()
        || cfg.coverage_mins.is_some()
        || spec_uses_random_element(spec, runtime.op_overrides());

    let raw_checks = match classify_cfg_checks_with_ctx(spec, runtime.cfg(), runtime) {
        Ok(c) => c,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };

    if needs_fallback || !raw_checks.liveness.is_empty() {
        if !runtime.needs_hir_fallback()
            && let Ok(fast_ctx) = FastEvalCtx::new(runtime, fast.static_shapes())
        {
            let backed = FastBackedSpecEvaluator::new(Arc::new(spec.clone()), fast, fast_ctx);
            return run_cluster_with_listener(&backed, runtime, cfg, listener, opts);
        }
        return run_cluster_with_listener(eval, runtime, cfg, listener, opts);
    }

    if let Err(err) = listener.set_nonblocking(true) {
        return CheckOutcome::ConfigError(format!(
            "Failed to configure listener nonblocking: {err}"
        ));
    }

    let plan = match build_cluster_plan(eval, runtime, cfg) {
        Ok(p) => p,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };

    if let Some(outcome) = eval_constant_checks(eval, runtime, &plan.checks, 0) {
        return outcome;
    }

    let Ok(fast_ctx) = FastEvalCtx::new(runtime, fast.static_shapes()) else {
        return run_cluster_with_listener(eval, runtime, cfg, listener, opts);
    };

    let backed = FastBackedSpecEvaluator::new(Arc::new(spec.clone()), fast, fast_ctx);
    let Ok(fast_ctx_exec) = FastEvalCtx::new(runtime, fast.static_shapes()) else {
        return run_cluster_with_listener(&backed, runtime, cfg, listener, opts);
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
        &plan.checks.invariants,
    );
    let box_invs = plan
        .checks
        .box_invariants
        .iter()
        .enumerate()
        .map(|(i, (name, expr, span))| {
            let (unskippable, read_vars) = expr_read_vars_mask(
                runtime.op_overrides(),
                &side_effects,
                &op_read_vars,
                spec.vars.len(),
                expr,
            );
            let compiled_target = plan.checks.box_invariant_targets.get(i).copied().flatten();
            FastBoxInvCheck {
                name: name.clone(),
                expr: expr.clone(),
                span: *span,
                read_vars,
                skippable: !unskippable,
                compiled_target,
            }
        })
        .collect();
    let action_props = plan
        .checks
        .action_props
        .iter()
        .cloned()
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
    let fast_checks = FastChecks {
        invs,
        box_invs,
        init_checks: plan.checks.init_checks.clone(),
        action_props,
    };

    let num_vars = spec.vars.len();
    let fp_mode = if plan.resolved.view.is_some() {
        IncrFpMode::None
    } else if fast_ctx_exec
        .symmetry_group()
        .is_some_and(|g| !g.is_trivial())
    {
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

    let launch = || {
        run_fast_with_runtime(
            &plan,
            &backed,
            fast,
            &fast_ctx_exec,
            runtime,
            &fast_checks,
            fp_mode,
            num_vars,
            listener,
            opts,
        )
    };

    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            let thread_meta = run_meta.clone();
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(s, move || {
                    let _meta_guard = TlcRunMetaGuard::push(thread_meta);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(runtime.intern());
                    launch()
                })
                .expect("failed to spawn fast cluster runtime thread")
                .join()
                .unwrap_or_else(|_| {
                    CheckOutcome::ConfigError("Fast cluster runtime thread panicked".to_owned())
                })
        })
    } else {
        launch()
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_fast_with_runtime(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    num_vars: usize,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to create tokio cluster runtime: {e}"
            ));
        }
    };

    let started = Instant::now();
    let intern = runtime.intern().clone();
    let vocab_hash = intern.vocab_hash();
    let static_str_count = u16::try_from(intern.str_count()).unwrap_or(u16::MAX);
    let has_invs = !fast_checks.invs.is_empty() || !fast_checks.box_invs.is_empty();
    let spec_arc = Arc::new(backed_eval.spec().clone());
    let snap_ctx = SnapshotEvalContext::from_ctx(&spec_arc, runtime);
    let shared = Arc::new(SharedNodeState::with_context(
        plan.nodes.len(),
        plan.node_id,
        vocab_hash,
        plan.config_hash,
        intern,
        static_str_count,
        Some(spec_arc),
        Some(snap_ctx),
        has_invs,
    ));
    shared
        .allow_lazy_state_wire
        .store(plan.resolved.view.is_some(), Ordering::Relaxed);

    let tokio_listener = match rt.block_on(async { TokioTcpListener::from_std(listener) }) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!("Failed to adopt cluster TCP listener: {e}"));
        }
    };

    let server_task = spawn_cluster_server(&rt, &shared, tokio_listener);
    let peer_clients = match rt.block_on(handshake_all_peers(plan, &shared, opts.handshake_timeout))
    {
        Ok(clients) => clients,
        Err(err_msg) => {
            shared.workers_done.store(true, Ordering::SeqCst);
            shared.mark_aborted();
            if shared.hold_server_open.load(Ordering::SeqCst)
                && !shared.finished.load(Ordering::SeqCst)
                && (shared.has_recorded_violation() || shared.has_any_continue_violation())
            {
                shared.trigger_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(30), server_task).await
                });
            } else {
                shared.trigger_full_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(2), server_task).await
                });
            }
            if shared.has_recorded_violation()
                || shared.finished.load(Ordering::SeqCst)
                || shared.has_any_continue_violation()
            {
                return finalize_outcome(&shared, &[], rt.handle(), started);
            }
            return CheckOutcome::ConfigError(err_msg);
        }
    };

    let (outbound_txs, writer_tasks) =
        spawn_peer_writers(&rt, plan, &peer_clients, &shared, opts.batch_delay);

    if plan.node_id == 0 {
        seed_coordinator_init_fast(
            plan,
            backed_eval,
            fast,
            fast_ctx,
            runtime,
            fast_checks,
            fp_mode,
            num_vars,
            &shared,
            &peer_clients,
            rt.handle(),
        );
    }
    shared.pending_work.fetch_sub(1, Ordering::SeqCst);

    let rt_handle = rt.handle();
    let run_meta = current_tlc_run_meta();
    std::thread::scope(|scope| {
        if plan.node_id == 0 {
            let q_shared = Arc::clone(&shared);
            let q_clients = peer_clients.clone();
            let q_meta = run_meta.clone();
            let poll_interval = opts.quiescence_poll_interval;
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let _meta_guard = q_meta.map(TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(runtime.intern());
                    rt_handle.block_on(coordinator_quiescence_loop(
                        plan,
                        backed_eval,
                        runtime,
                        q_shared,
                        q_clients,
                        poll_interval,
                        started,
                    ));
                })
                .expect("failed to spawn fast cluster quiescence thread");
        }
        for _ in 0..plan.workers {
            let w_shared = Arc::clone(&shared);
            let w_txs = &outbound_txs;
            let w_clients = &peer_clients;
            let w_meta = run_meta.clone();
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let _meta_guard = w_meta.map(TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(runtime.intern());
                    worker_loop_fast(
                        plan,
                        backed_eval,
                        fast,
                        fast_ctx,
                        runtime,
                        fast_checks,
                        fp_mode,
                        num_vars,
                        &w_shared,
                        w_txs,
                        w_clients,
                        rt_handle,
                    );
                })
                .expect("failed to spawn fast cluster worker thread");
        }
    });

    maybe_broadcast_fatal_error(plan.node_id, &shared, &peer_clients, rt.handle());
    drop(outbound_txs);
    shared.workers_done.store(true, Ordering::SeqCst);
    for wt in writer_tasks {
        let _ = rt.block_on(wt);
    }
    shared.trigger_full_shutdown();
    let _ = rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });

    finalize_outcome(&shared, &peer_clients, rt.handle(), started)
}

#[inline]
fn bind_fast_sink<'a, F>(_: &'a Bump, f: F) -> F
where
    F: FnMut(&[AVal<'a>], u128, Option<&str>, Option<eistla_ir::Span>) -> EvalResult<bool>,
{
    f
}

fn avals_have_dynamic_text(
    ctx: &FastEvalCtx<'_>,
    shared: &SharedNodeState,
    avals: &[AVal<'_>],
) -> bool {
    avals.iter().any(|av| {
        av.has_dynamic_text(
            ctx.shapes(),
            shared.static_str_count,
            shared.static_atom_count,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_cluster_state_fp_fast<'a>(
    _backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    ctx: &'a FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    shared: &SharedNodeState,
    bump: &'a Bump,
    cache: Option<&mut StateCache<'_, 'a>>,
    plan: &ClusterPlan,
    state: &[AVal<'a>],
    parent: Option<&[AVal<'a>]>,
    parent_var_fps: Option<&[u128]>,
    changed_vars: u128,
    fp_mode: IncrFpMode,
    sym_cache: &mut SymParentCache,
    out_var_fps: &mut [u128],
) -> EvalResult<(u128, bool)> {
    if let Some(view_op) = plan.resolved.view {
        let raw_view_val = fast.eval_op_fast(ctx, bump, cache, view_op, state, None, false, &[])?;
        let view_val = if raw_view_val.has_lazy_set() {
            raw_view_val.canonicalize_finite_lazy_sets(
                bump,
                ctx.shapes(),
                eistla_ir::Span::default(),
            )?
        } else {
            raw_view_val
        };
        let fp = if view_val.has_dynamic_text(
            ctx.shapes(),
            shared.static_str_count,
            shared.static_atom_count,
        ) {
            let st = State(Box::from([view_val.to_value(ctx.shapes())]));
            cluster_canonical_fp128(
                runtime,
                &st,
                shared.static_str_count,
                shared.static_atom_count,
            )?
        } else {
            match ctx.symmetry_group() {
                Some(sym) if !sym.is_trivial() => {
                    sym.canonical_fp128_aval(&[view_val], ctx.shapes())?
                }
                _ => fingerprint128_aval_nosym(view_val, ctx.shapes())?,
            }
        };
        return Ok((fp, false));
    }

    let mut canon_buf: Vec<AVal<'a>> = Vec::new();
    let state_canon: &[AVal<'a>] = if state.iter().any(|av| av.has_lazy_set()) {
        canon_buf.reserve(state.len());
        for &av in state {
            if av.has_lazy_set() {
                canon_buf.push(av.canonicalize_finite_lazy_sets(
                    bump,
                    ctx.shapes(),
                    eistla_ir::Span::default(),
                )?);
            } else {
                canon_buf.push(av);
            }
        }
        &canon_buf
    } else {
        state
    };

    if avals_have_dynamic_text(ctx, shared, state_canon) {
        let st = aval_slice_to_state(state_canon, ctx.shapes());
        let fp = cluster_canonical_fp128(
            runtime,
            &st,
            shared.static_str_count,
            shared.static_atom_count,
        )?;
        return Ok((fp, false));
    }

    if let Some(sym) = ctx.symmetry_group()
        && !sym.is_trivial()
    {
        if fp_mode == IncrFpMode::Sym && parent.is_some() && parent_var_fps.is_some() {
            let (fp, _) = sym.canonical_fp128_aval_incremental(
                state_canon,
                parent,
                changed_vars,
                ctx.shapes(),
                Some(sym_cache),
                out_var_fps,
            )?;
            return Ok((fp, true));
        }
        let fp = sym.canonical_fp128_aval(state_canon, ctx.shapes())?;
        return Ok((fp, false));
    }

    if fp_mode == IncrFpMode::Plain {
        if let Some(prev) = parent_var_fps {
            out_var_fps.copy_from_slice(prev);
            let mut m = changed_vars;
            while m != 0 {
                let v = m.trailing_zeros() as usize;
                m &= m - 1;
                if v < state_canon.len() {
                    out_var_fps[v] = fingerprint128_aval_nosym(state_canon[v], ctx.shapes())?;
                }
            }
        } else {
            for (v, &av) in state_canon.iter().enumerate() {
                out_var_fps[v] = fingerprint128_aval_nosym(av, ctx.shapes())?;
            }
        }
        return Ok((plain_state_fp_from_var_fps(out_var_fps), true));
    }

    Ok((sip128_aval_slice(state_canon, ctx.shapes())?, false))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn seed_coordinator_init_fast(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    num_vars: usize,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    if !check_assumes(backed_eval, runtime, shared, peer_clients, rt_handle) {
        return;
    }

    if plan.resolved.is_assume_only {
        let regs = runtime.tlc_registers_snapshot();
        shared.merge_collected_registers(&regs);
        if plan.nodes.len() > 1 && !broadcast_tlc_registers(shared, peer_clients, rt_handle, &regs)
        {
            return;
        }
        shared.mark_init_ready();
        return;
    }

    let bump = Bump::new();
    let (m0, m1, m2) = fast.memo_counts();
    let mut cache_storage = StateCacheStorage::new(m0, m1, m2);
    let mut sym_cache = SymParentCache::default();
    let mut var_fp_buf = vec![0u128; num_vars];
    let mut seen_init = HashSet::new();
    let mut pending_remote: Vec<(usize, OutgoingItem)> = Vec::new();
    let mut aborted = false;

    if plan.resolved.has_init {
        let _init_scope = TlcScopeGuard::push(TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
        let mut emit = |vars: &[AVal<'_>]| -> EvalResult<bool> {
            if shared.is_stopped() {
                return Ok(false);
            }
            shared.generated_count.fetch_add(1, Ordering::SeqCst);
            shared.init_generated.fetch_add(1, Ordering::SeqCst);

            let s0 = aval_slice_to_state(vars, fast_ctx.shapes());
            let init_trace = vec![TraceState {
                action_label: INIT_LABEL.to_owned(),
                state: s0.clone(),
            }];
            let s0_fp_seed = s0.fingerprint128().unwrap_or(0);

            {
                let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                    level: 0,
                    diameter: 1,
                    distinct: i64::try_from(seen_init.len().saturating_add(1)).unwrap_or(i64::MAX),
                    queue: i64::try_from(seen_init.len().saturating_add(1)).unwrap_or(i64::MAX),
                    rng_state: Some(mix_state_rng_seed(
                        runtime.rng_seed(),
                        s0_fp_seed,
                        0xA5A5_5A5A_u64,
                    )),
                });
                let init_prov = ClusterInitTraceProvider { state: &s0 };
                let init_trace_guard = TlcTraceGuard::push(&init_prov);

                for (label, expr, span) in &fast_checks.init_checks {
                    let mut cache = cache_storage.session(&bump);
                    match fast.eval_expr_fast(
                        fast_ctx,
                        &bump,
                        Some(&mut cache),
                        expr,
                        vars,
                        None,
                        false,
                    ) {
                        Ok(val) => match val.as_bool(*span) {
                            Ok(true) => {}
                            Ok(false) => {
                                drop(init_trace_guard);
                                let v = Violation::ActionProperty {
                                    label: label.clone(),
                                    span: Some(*span),
                                    in_init: true,
                                    trace: init_trace,
                                };
                                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                                aborted = true;
                                return Ok(false);
                            }
                            Err(err) => {
                                drop(init_trace_guard);
                                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                                aborted = true;
                                return Ok(false);
                            }
                        },
                        Err(err) => {
                            drop(init_trace_guard);
                            let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                            aborted = true;
                            return Ok(false);
                        }
                    }
                }

                let mut inv_cache = cache_storage.session(&bump);
                if let Some(violation) = check_fast_invariants(
                    fast,
                    fast_ctx,
                    &bump,
                    &mut inv_cache,
                    &fast_checks.invs,
                    &fast_checks.box_invs,
                    vars,
                    u128::MAX,
                    true,
                    || init_trace.clone(),
                ) {
                    drop(init_trace_guard);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
                    aborted = true;
                    return Ok(false);
                }

                let mut c_cache = cache_storage.session(&bump);
                match eval_all_state_constraints_fast(
                    fast,
                    fast_ctx,
                    &bump,
                    Some(&mut c_cache),
                    &plan.resolved,
                    vars,
                ) {
                    Ok(true) => {}
                    Ok(false) => return Ok(true),
                    Err(err) => {
                        drop(init_trace_guard);
                        let code = constraint_err_code(&err);
                        let v = eval_error_to_violation(&err, code, 75, true, init_trace);
                        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                        aborted = true;
                        return Ok(false);
                    }
                }
            }

            let mut fp_cache = cache_storage.session(&bump);
            let fp128 = match compute_cluster_state_fp_fast(
                backed_eval,
                fast,
                fast_ctx,
                runtime,
                shared,
                &bump,
                Some(&mut fp_cache),
                plan,
                vars,
                None,
                None,
                u128::MAX,
                fp_mode,
                &mut sym_cache,
                &mut var_fp_buf,
            ) {
                Ok((fp, _)) => fp,
                Err(err) => {
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    aborted = true;
                    return Ok(false);
                }
            };

            let s0_canon_liveness = if plan.track_liveness {
                let canon = if plan.resolved.view.is_none() {
                    match canonicalize_state_lazy_sets(&s0) {
                        Ok(c) => c.into_owned(),
                        Err(err) => {
                            let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                            aborted = true;
                            return Ok(false);
                        }
                    }
                } else {
                    s0.clone()
                };
                shared
                    .concrete_init_states
                    .lock()
                    .expect("concrete_init_states lock poisoned")
                    .push(canon.clone());
                Some(canon)
            } else {
                None
            };

            if !seen_init.insert(fp128) {
                return Ok(true);
            }
            shared.init_distinct.fetch_add(1, Ordering::SeqCst);

            let s0 = match s0_canon_liveness {
                Some(canon) => canon,
                None if plan.resolved.view.is_none() => match canonicalize_state_lazy_sets(&s0) {
                    Ok(c) => c.into_owned(),
                    Err(err) => {
                        let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                        aborted = true;
                        return Ok(false);
                    }
                },
                None => s0,
            };
            let owner = owner_for_fp(fp128, plan.nodes.len());
            if owner == 0 {
                if plan.nodes.len() > 1
                    && let Err(err) =
                        check_state_encodable_with_lazy_fallback(&s0, plan.resolved.view.is_some())
                {
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    aborted = true;
                    return Ok(false);
                }
                shared.ingest_state_with_inv(
                    fp128,
                    0,
                    u32::MAX,
                    0,
                    INIT_LABEL.to_owned(),
                    s0,
                    true,
                );
            } else {
                let cctx = shared.codec_ctx();
                let encoded_state =
                    match encode_state_with_ctx_opt(&s0, &cctx, plan.resolved.view.is_some()) {
                        Ok(b) => b,
                        Err(err) => {
                            let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                            aborted = true;
                            return Ok(false);
                        }
                    };
                pending_remote.push((
                    owner,
                    OutgoingItem {
                        fp128,
                        parent_fp128: 0,
                        parent_node: u32::MAX,
                        depth: 0,
                        action_label: INIT_LABEL.to_owned(),
                        encoded_state,
                        skip_enqueue: false,
                        inv_checked: true,
                        register_updates: Vec::new(),
                    },
                ));
            }
            Ok(true)
        };

        let init_res = match &plan.resolved.init_op {
            Some(op) => fast.generate_init_fast(fast_ctx, &bump, *op, &mut emit),
            None => {
                fast.generate_init_expr_fast(fast_ctx, &bump, &plan.resolved.init_expr, &mut emit)
            }
        };
        if let Err(err) = init_res
            && !aborted
        {
            let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
            return;
        }
        if aborted {
            return;
        }
    }

    if !plan.resolved.is_assume_only && !plan.has_next && !shared.is_stopped() {
        let v = Violation::EvalFailure {
            exit_code: 75,
            message: "No next state actions defined to generate successor states from.".to_owned(),
            trace: Vec::new(),
        };
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        return;
    }

    if runtime.tlc_exit_requested() {
        trigger_cluster_exit(shared, peer_clients, rt_handle);
    }

    let regs = runtime.tlc_registers_snapshot();
    shared.merge_collected_registers(&regs);
    if plan.nodes.len() > 1 {
        if !pending_remote.is_empty()
            && let Err(err_msg) = send_remote_init_states_sync(
                plan.nodes.len(),
                plan.batch_size,
                shared,
                peer_clients,
                rt_handle,
                pending_remote,
            )
        {
            shared.set_fatal_error(err_msg);
            return;
        }
        if !broadcast_tlc_registers(shared, peer_clients, rt_handle, &regs) {
            return;
        }
    }

    shared.mark_init_ready();
}

#[allow(clippy::too_many_arguments)]
fn worker_loop_fast(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    num_vars: usize,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    let _reg_guard = TlcWorkerRegGuard::enter(HashMap::new());
    let mut bump = Bump::new();
    let (m0, m1, m2) = fast.memo_counts();
    let mut parent_cache_storage = StateCacheStorage::new(m0, m1, m2);
    let mut child_cache_storage = StateCacheStorage::new(m0, m1, m2);
    let mut action_cache_storage = StateCacheStorage::new(m0, m1, m2);
    let mut sym_cache = SymParentCache::default();
    let mut parent_var_fp_buf = vec![0u128; num_vars];
    let mut next_var_fp_buf = vec![0u128; num_vars];

    while let Some(item) = shared.pop_work() {
        shared.in_flight_work_items.fetch_add(1, Ordering::SeqCst);
        let _in_flight_guard = InFlightWorkGuard(shared);
        shared.checked_count.fetch_add(1, Ordering::SeqCst);
        bump.reset();
        let ok = process_work_item_fast(
            plan,
            backed_eval,
            fast,
            fast_ctx,
            runtime,
            fast_checks,
            fp_mode,
            num_vars,
            shared,
            outbound_txs,
            peer_clients,
            rt_handle,
            item,
            &bump,
            &mut parent_cache_storage,
            &mut child_cache_storage,
            &mut action_cache_storage,
            &mut sym_cache,
            &mut parent_var_fp_buf,
            &mut next_var_fp_buf,
        );
        shared.pending_work.fetch_sub(1, Ordering::SeqCst);
        if !ok || shared.is_stopped() {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn process_work_item_fast(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    num_vars: usize,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    item: QueuedState,
    bump: &Bump,
    parent_cache_storage: &mut StateCacheStorage,
    child_cache_storage: &mut StateCacheStorage,
    action_cache_storage: &mut StateCacheStorage,
    sym_cache: &mut SymParentCache,
    parent_var_fp_buf: &mut [u128],
    next_var_fp_buf: &mut [u128],
) -> bool {
    let _step_reg_flush = StepRegFlushGuard {
        ctx: runtime,
        shared,
        peer_clients,
        rt_handle,
    };
    reset_local_violation_raised();
    let QueuedState {
        fp128,
        depth,
        state,
    } = item;

    drain_and_restore_pending_registers(shared, runtime);

    let cur_fp_seed = state.fingerprint128().unwrap_or(0);
    let max_d = shared.max_depth.load(Ordering::Relaxed).max(depth);
    let distinct_now =
        i64::try_from(shared.distinct_count.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
    let queue_now = i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);

    let parent_avals: Vec<AVal<'_>> = match state
        .0
        .iter()
        .map(|v| AVal::from_value(v, fast_ctx.shapes(), bump))
        .collect::<EvalResult<Vec<_>>>()
    {
        Ok(av) => av,
        Err(err) => {
            if let Some(trace) =
                reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
            {
                let v = eval_error_to_violation(&err, 75, 75, false, trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
            } else if plan.checkpoint_dir.is_some()
                && !take_local_violation_raised()
                && shared.is_stopped()
            {
                shared.requeue_unexpanded(QueuedState {
                    fp128,
                    depth,
                    state,
                });
                shared.checked_count.fetch_sub(1, Ordering::SeqCst);
            }
            return false;
        }
    };

    let has_invs = !fast_checks.invs.is_empty() || !fast_checks.box_invs.is_empty();
    if depth > 0 && has_invs {
        if shared.try_claim_inv_check(fp128) {
            let local_exit_before = current_thread_tlc_exit_epoch();
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(depth),
                diameter: i64::from(max_d).saturating_add(1),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(
                    runtime.rng_seed(),
                    cur_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let cur_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: fp128,
                extra_child: None,
                incoming: None,
                outgoing: None,
            };
            let _inv_trace = TlcTraceGuard::push(&cur_trace_prov);
            let mut inv_cache = parent_cache_storage.session(bump);
            if let Some(violation) = check_fast_invariants(
                fast,
                fast_ctx,
                bump,
                &mut inv_cache,
                &fast_checks.invs,
                &fast_checks.box_invs,
                &parent_avals,
                u128::MAX,
                false,
                || {
                    reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, shared.node_id)
                        .unwrap_or_default()
                },
            ) {
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(fp128);
                    return true;
                }
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
                return false;
            }
            if runtime.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            shared.mark_inv_checked(fp128);
        } else if !shared.wait_for_inv_checked(fp128) {
            if plan.checkpoint_dir.is_some()
                && shared.is_stopped()
                && !take_local_violation_raised()
            {
                shared.requeue_unexpanded(QueuedState {
                    fp128,
                    depth,
                    state,
                });
                shared.checked_count.fetch_sub(1, Ordering::SeqCst);
            }
            return false;
        }
        if !flush_dirty_registers(runtime, shared, peer_clients, rt_handle) {
            if plan.checkpoint_dir.is_some()
                && shared.is_stopped()
                && !take_local_violation_raised()
            {
                shared.requeue_unexpanded(QueuedState {
                    fp128,
                    depth,
                    state,
                });
                shared.checked_count.fetch_sub(1, Ordering::SeqCst);
            }
            return false;
        }
    }

    if shared.is_stopped() {
        if plan.checkpoint_dir.is_some() && !take_local_violation_raised() {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }

    if runtime.tlc_exit_requested() || shared.is_exit_requested() {
        shared.requeue_unexpanded(QueuedState {
            fp128,
            depth,
            state,
        });
        if runtime.tlc_exit_requested() {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
        }
        return true;
    }

    let parent_is_dyn = avals_have_dynamic_text(fast_ctx, shared, &parent_avals);
    let parent_var_fps_opt: Option<&[u128]> =
        if !parent_is_dyn && fp_mode == IncrFpMode::Plain && parent_avals.len() == num_vars {
            let mut all_ok = true;
            for (i, &av) in parent_avals.iter().enumerate() {
                if let Ok(vfp) = fingerprint128_aval_nosym(av, fast_ctx.shapes()) {
                    parent_var_fp_buf[i] = vfp;
                } else {
                    all_ok = false;
                    break;
                }
            }
            all_ok.then_some(&parent_var_fp_buf[..num_vars])
        } else {
            None
        };

    let mut any_transition = false;
    let mut aborted = false;
    let mut stopped_clean = false;
    let mut pending_inv_err: Option<PendingInvErr> = None;
    let mut pre_exit_states: Vec<PreExitCandidate> = Vec::new();
    let mut step_dispatched_remote: HashSet<u128> = HashSet::new();
    let mut stutter_ok_mask = 0u64;
    let mut stutter_bad_mask = 0u64;

    let next_res = {
        let next_lvl = i64::from(depth).saturating_add(1);
        let _next_scope = TlcScopeGuard::push(TlcScopeState {
            level: next_lvl,
            diameter: i64::from(max_d).saturating_add(1),
            distinct: i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX),
            queue: i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
            rng_state: Some(mix_state_rng_seed(runtime.rng_seed(), cur_fp_seed, 0)),
        });
        let parent_trace_prov = ClusterTraceProvider {
            shared,
            peer_clients,
            rt_handle,
            base_fp128: fp128,
            extra_child: None,
            incoming: None,
            outgoing: None,
        };
        let _parent_trace = TlcTraceGuard::push(&parent_trace_prov);

        let mut parent_cache = parent_cache_storage.session(bump);
        let step_exit_before = runtime.tlc_exit_requested();
        let initial_gen_exit_epoch = current_thread_tlc_exit_epoch();
        let mut gen_exit_epoch = initial_gen_exit_epoch;
        let mut sink = bind_fast_sink(bump, |next_vars, changed_vars, action_name, action_span| {
            let cur_gen_epoch = current_thread_tlc_exit_epoch();
            let this_tr_triggered_exit = cur_gen_epoch != gen_exit_epoch;
            gen_exit_epoch = cur_gen_epoch;
            let step_exit = StepExitGuard {
                exit_before: step_exit_before,
                this_tr_triggered_exit,
                cur_gen_epoch,
            };
            if shared.is_stopped() {
                aborted = true;
                return Ok(false);
            }
            if let Some(mut first) = pending_inv_err.take() {
                if step_exit.triggered_locally() {
                    stopped_clean = true;
                    return Ok(false);
                }
                if has_invs {
                    let local_exit_before = current_thread_tlc_exit_epoch();
                    let mut inv_cache = child_cache_storage.session(bump);
                    if let Some(second_v) = check_fast_invariants(
                        fast,
                        fast_ctx,
                        bump,
                        &mut inv_cache,
                        &fast_checks.invs,
                        &fast_checks.box_invs,
                        next_vars,
                        u128::MAX,
                        false,
                        Vec::new,
                    ) {
                        if current_thread_tlc_exit_epoch() != local_exit_before {
                            trigger_cluster_exit(shared, peer_clients, rt_handle);
                            stopped_clean = true;
                            return Ok(false);
                        }
                        if is_inv_type_err_violation(&second_v) {
                            if let Violation::EvalFailure { exit_code, .. } = &mut first.violation {
                                *exit_code = 75;
                            }
                            if !check_pre_exit_invariants(
                                plan,
                                backed_eval,
                                runtime,
                                shared,
                                peer_clients,
                                rt_handle,
                                fp128,
                                depth,
                                &mut pre_exit_states,
                            ) {
                                aborted = true;
                                return Ok(false);
                            }
                            report_lazy_transition_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                fp128,
                                plan.node_id,
                                first.label,
                                first.state,
                                first.violation,
                            );
                            aborted = true;
                            return Ok(false);
                        }
                    }
                    if current_thread_tlc_exit_epoch() != local_exit_before {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        stopped_clean = true;
                        return Ok(false);
                    }
                }
                pending_inv_err = Some(first);
                return Ok(true);
            }
            any_transition = true;
            if runtime.tlc_exit_requested()
                && !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    fp128,
                    depth,
                    &mut pre_exit_states,
                )
            {
                aborted = true;
                return Ok(false);
            }
            let ctrl = process_fast_transition(
                plan,
                backed_eval,
                fast,
                fast_ctx,
                runtime,
                fast_checks,
                fp_mode,
                shared,
                outbound_txs,
                peer_clients,
                rt_handle,
                bump,
                child_cache_storage,
                action_cache_storage,
                sym_cache,
                fp128,
                depth,
                &parent_avals,
                (!parent_is_dyn).then_some(parent_avals.as_slice()),
                parent_var_fps_opt,
                next_vars,
                changed_vars,
                action_name,
                action_span,
                &mut stutter_ok_mask,
                &mut stutter_bad_mask,
                next_var_fp_buf,
                step_exit,
                &mut pre_exit_states,
                &mut step_dispatched_remote,
                &mut pending_inv_err,
            );
            match ctrl {
                TransitionControl::Continue => Ok(true),
                TransitionControl::StopClean => {
                    stopped_clean = true;
                    Ok(false)
                }
                TransitionControl::Abort => {
                    aborted = true;
                    Ok(false)
                }
            }
        });

        let res = match &plan.resolved.next_op {
            Some(op) => fast.generate_next_fast(
                fast_ctx,
                bump,
                &mut parent_cache,
                *op,
                &parent_avals,
                &mut sink,
            ),
            None => match &plan.resolved.next_expr {
                Some(expr) => fast.generate_next_expr_fast(
                    fast_ctx,
                    bump,
                    &mut parent_cache,
                    expr,
                    &parent_avals,
                    &mut sink,
                ),
                None => Ok(()),
            },
        };
        (res, step_exit_before, initial_gen_exit_epoch)
    };
    let (next_res, step_exit_before, initial_gen_exit_epoch) = next_res;

    if aborted {
        if plan.checkpoint_dir.is_some() && !take_local_violation_raised() && shared.is_stopped() {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }
    if stopped_clean {
        if runtime.tlc_exit_requested() {
            if !check_pre_exit_invariants(
                plan,
                backed_eval,
                runtime,
                shared,
                peer_clients,
                rt_handle,
                fp128,
                depth,
                &mut pre_exit_states,
            ) {
                return false;
            }
            trigger_cluster_exit(shared, peer_clients, rt_handle);
        }
        return true;
    }
    if let Some(mut first) = pending_inv_err.take() {
        if !check_pre_exit_invariants(
            plan,
            backed_eval,
            runtime,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        if step_exit_before || current_thread_tlc_exit_epoch() != initial_gen_exit_epoch {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
            return true;
        }
        if let Err(ref err) = next_res
            && let Violation::EvalFailure { exit_code, .. } = &mut first.violation
        {
            *exit_code = next_eval_err_code(err);
        }
        report_lazy_transition_violation(
            shared,
            peer_clients,
            rt_handle,
            fp128,
            plan.node_id,
            first.label,
            first.state,
            first.violation,
        );
        return false;
    }
    if let Err(err) = next_res {
        if !check_pre_exit_invariants(
            plan,
            backed_eval,
            runtime,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        if step_exit_before || current_thread_tlc_exit_epoch() != initial_gen_exit_epoch {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
            return true;
        }
        if let Some(trace) =
            reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
        {
            let code = next_eval_err_code(&err);
            let v = eval_error_to_violation(&err, code, 14, false, trace);
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        } else if plan.checkpoint_dir.is_some()
            && !take_local_violation_raised()
            && shared.is_stopped()
        {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }

    if runtime.tlc_exit_requested() {
        if !check_pre_exit_invariants(
            plan,
            backed_eval,
            runtime,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        trigger_cluster_exit(shared, peer_clients, rt_handle);
    }

    if !any_transition && plan.check_deadlock && !runtime.tlc_exit_requested() {
        let term_res: EvalResult<bool> = if let Some(term_op) = plan.resolved.terminal {
            let span = fast_ctx.spec().op(term_op).span;
            match fast.eval_op_fast(
                fast_ctx,
                bump,
                None,
                term_op,
                &parent_avals,
                None,
                false,
                &[],
            ) {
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
                if let Some(trace) =
                    reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
                {
                    let v = Violation::Deadlock { trace };
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                } else if plan.checkpoint_dir.is_some()
                    && !take_local_violation_raised()
                    && shared.is_stopped()
                {
                    shared.requeue_unexpanded(QueuedState {
                        fp128,
                        depth,
                        state,
                    });
                    shared.checked_count.fetch_sub(1, Ordering::SeqCst);
                }
                return false;
            }
            Err(err) => {
                if let Some(trace) =
                    reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
                {
                    let v = eval_error_to_violation(&err, 75, 75, false, trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                } else if plan.checkpoint_dir.is_some()
                    && !take_local_violation_raised()
                    && shared.is_stopped()
                {
                    shared.requeue_unexpanded(QueuedState {
                        fp128,
                        depth,
                        state,
                    });
                    shared.checked_count.fetch_sub(1, Ordering::SeqCst);
                }
                return false;
            }
        }
    }

    true
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn process_fast_transition<'a>(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &'a FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    bump: &'a Bump,
    child_cache_storage: &mut StateCacheStorage,
    action_cache_storage: &mut StateCacheStorage,
    sym_cache: &mut SymParentCache,
    parent_fp128: u128,
    parent_depth: u32,
    parent_avals: &[AVal<'a>],
    parent_static_avals: Option<&[AVal<'a>]>,
    parent_var_fps: Option<&[u128]>,
    next_vars: &[AVal<'a>],
    changed_vars: u128,
    action_name: Option<&str>,
    action_span: Option<eistla_ir::Span>,
    stutter_ok_mask: &mut u64,
    stutter_bad_mask: &mut u64,
    next_var_fp_buf: &mut [u128],
    step_exit: StepExitGuard,
    pre_exit_states: &mut Vec<PreExitCandidate>,
    step_dispatched_remote: &mut HashSet<u128>,
    pending_inv_err: &mut Option<PendingInvErr>,
) -> TransitionControl {
    let label = format_action_label(action_name, action_span, &runtime.spec().module_names);
    if plan.resolved.postcondition.is_some() || plan.collect_coverage {
        let act_key = action_name.unwrap_or("Next");
        let act_loc = action_span.map(|s| s.format_tlc(&runtime.spec().module_names));
        shared.record_action_generated(act_key, act_loc, 1);
    }
    let next_state = aval_slice_to_state(next_vars, fast_ctx.shapes());
    let next_lvl = i64::from(parent_depth).saturating_add(1);
    let child_fp_seed = next_state.fingerprint128().unwrap_or(0);
    let _child_scope = TlcScopeGuard::push(TlcScopeState {
        level: next_lvl,
        diameter: i64::from(shared.max_depth.load(Ordering::Relaxed).max(parent_depth))
            .saturating_add(2),
        distinct: i64::try_from(shared.distinct_count.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
        queue: i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
        rng_state: Some(mix_state_rng_seed(
            runtime.rng_seed(),
            child_fp_seed,
            0xA5A5_5A5A_u64,
        )),
    });
    let tr_action = TlcActionInfo {
        name: action_name.unwrap_or_default().to_owned(),
        span: action_span,
        context: None,
    };
    let action_trace_prov = ClusterTraceProvider {
        shared,
        peer_clients,
        rt_handle,
        base_fp128: parent_fp128,
        extra_child: None,
        incoming: None,
        outgoing: Some(tr_action),
    };
    let _action_trace = TlcTraceGuard::push(&action_trace_prov);

    let has_constraints = !plan.resolved.action_constraints.is_empty()
        || !plan.resolved.constraints.is_empty()
        || plan.resolved.type_constraint.is_some();
    let has_invs = !fast_checks.invs.is_empty() || !fast_checks.box_invs.is_empty();

    if has_constraints {
        let mut in_model = true;
        let mut a_cache = action_cache_storage.session(bump);
        match eval_action_constraints_fast(
            fast,
            fast_ctx,
            bump,
            Some(&mut a_cache),
            &plan.resolved.action_constraints,
            parent_avals,
            next_vars,
        ) {
            Ok(true) => {}
            Ok(false) => in_model = false,
            Err(err) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return TransitionControl::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return TransitionControl::Abort;
            }
        }
        if in_model {
            let mut c_cache = child_cache_storage.session(bump);
            match eval_all_state_constraints_fast(
                fast,
                fast_ctx,
                bump,
                Some(&mut c_cache),
                &plan.resolved,
                next_vars,
            ) {
                Ok(true) => {}
                Ok(false) => in_model = false,
                Err(err) => {
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    if step_exit.triggered_locally() {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        return TransitionControl::StopClean;
                    }
                    report_transition_error(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        &err,
                    );
                    return TransitionControl::Abort;
                }
            }
        }
        if !in_model {
            let mut inv_cache = child_cache_storage.session(bump);
            if let Some(quick) = check_fast_invariants(
                fast,
                fast_ctx,
                bump,
                &mut inv_cache,
                &fast_checks.invs,
                &fast_checks.box_invs,
                next_vars,
                changed_vars,
                false,
                Vec::new,
            ) {
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    return TransitionControl::StopClean;
                }
                if is_inv_type_err_violation(&quick) {
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: next_state,
                        violation: quick,
                    });
                    return TransitionControl::Continue;
                }
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return TransitionControl::Abort;
            }
            if !fast_checks.action_props.is_empty() {
                let mut act_cache = action_cache_storage.session(bump);
                if let Some(quick) = check_fast_action_props(
                    fast,
                    fast_ctx,
                    bump,
                    Some(&mut act_cache),
                    &fast_checks.action_props,
                    parent_avals,
                    next_vars,
                    changed_vars,
                    stutter_ok_mask,
                    stutter_bad_mask,
                    Vec::new,
                ) {
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    if step_exit.triggered_locally() {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        shared.generated_count.fetch_add(1, Ordering::SeqCst);
                        return TransitionControl::StopClean;
                    }
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        quick,
                    );
                    return TransitionControl::Abort;
                }
            }
            shared.generated_count.fetch_add(1, Ordering::SeqCst);
            if runtime.tlc_exit_requested() {
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return TransitionControl::StopClean;
            }
            return TransitionControl::Continue;
        }
    }

    let mut already_checked_exit_inv = false;
    if runtime.tlc_exit_requested() {
        if !check_pre_exit_invariants(
            plan,
            backed_eval,
            runtime,
            shared,
            peer_clients,
            rt_handle,
            parent_fp128,
            parent_depth,
            pre_exit_states,
        ) {
            return TransitionControl::Abort;
        }
        trigger_cluster_exit(shared, peer_clients, rt_handle);
        if has_invs {
            let mut fp_cache = child_cache_storage.session(bump);
            let already_visited = match compute_cluster_state_fp_fast(
                backed_eval,
                fast,
                fast_ctx,
                runtime,
                shared,
                bump,
                Some(&mut fp_cache),
                plan,
                next_vars,
                parent_static_avals,
                parent_var_fps,
                changed_vars,
                fp_mode,
                sym_cache,
                next_var_fp_buf,
            ) {
                Ok((fp, _)) => {
                    step_dispatched_remote.contains(&fp)
                        || is_state_inv_checked_before_dispatch(
                            plan,
                            shared,
                            peer_clients,
                            rt_handle,
                            fp,
                        )
                }
                Err(_) => false,
            };
            if already_visited {
                dispatch_successor_visited_only(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    outbound_txs,
                    parent_fp128,
                    parent_depth,
                    label.clone(),
                    &next_state,
                );
                if !fast_checks.action_props.is_empty() {
                    let mut act_cache = action_cache_storage.session(bump);
                    if let Some(quick) = check_fast_action_props(
                        fast,
                        fast_ctx,
                        bump,
                        Some(&mut act_cache),
                        &fast_checks.action_props,
                        parent_avals,
                        next_vars,
                        changed_vars,
                        stutter_ok_mask,
                        stutter_bad_mask,
                        Vec::new,
                    ) {
                        if step_exit.triggered_locally() {
                            return TransitionControl::StopClean;
                        }
                        report_lazy_transition_violation(
                            shared,
                            peer_clients,
                            rt_handle,
                            parent_fp128,
                            plan.node_id,
                            label,
                            next_state,
                            quick,
                        );
                        return TransitionControl::Abort;
                    }
                }
                return TransitionControl::Continue;
            }
            let mut inv_cache = child_cache_storage.session(bump);
            if let Some(quick) = check_fast_invariants(
                fast,
                fast_ctx,
                bump,
                &mut inv_cache,
                &fast_checks.invs,
                &fast_checks.box_invs,
                next_vars,
                changed_vars,
                false,
                Vec::new,
            ) {
                if step_exit.triggered_locally() {
                    dispatch_successor_visited_only(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        outbound_txs,
                        parent_fp128,
                        parent_depth,
                        label,
                        &next_state,
                    );
                    return TransitionControl::StopClean;
                }
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return TransitionControl::Abort;
            }
            already_checked_exit_inv = true;
        }
    }

    let pre_snap = if !runtime.tlc_exit_requested() && has_invs && !already_checked_exit_inv {
        Some((label.clone(), next_state.clone()))
    } else {
        None
    };

    match dispatch_fast_successor(
        plan,
        backed_eval,
        fast,
        fast_ctx,
        runtime,
        fast_checks,
        fp_mode,
        shared,
        outbound_txs,
        peer_clients,
        rt_handle,
        bump,
        child_cache_storage,
        action_cache_storage,
        sym_cache,
        parent_fp128,
        parent_depth,
        parent_avals,
        parent_static_avals,
        parent_var_fps,
        next_vars,
        changed_vars,
        label,
        next_state,
        stutter_ok_mask,
        stutter_bad_mask,
        next_var_fp_buf,
        step_exit,
        pre_exit_states,
        step_dispatched_remote,
        already_checked_exit_inv,
        has_invs,
        pending_inv_err,
    ) {
        DispatchOutcome::Local | DispatchOutcome::PendingInvErr => TransitionControl::Continue,
        DispatchOutcome::Remote {
            fp128,
            owner,
            inv_checked,
        } => {
            step_dispatched_remote.insert(fp128);
            if let Some((pre_label, pre_state)) = pre_snap
                && !inv_checked
                && !runtime.tlc_exit_requested()
                && !pre_exit_states.iter().any(|c| c.fp128 == fp128)
            {
                pre_exit_states.push(PreExitCandidate {
                    label: pre_label,
                    state: pre_state,
                    fp128,
                    owner,
                });
            }
            TransitionControl::Continue
        }
        DispatchOutcome::StopClean => TransitionControl::StopClean,
        DispatchOutcome::Aborted => TransitionControl::Abort,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_fast_successor<'a>(
    plan: &ClusterPlan,
    backed_eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &'a FastEvalCtx<'_>,
    runtime: &RuntimeContext,
    fast_checks: &FastChecks,
    fp_mode: IncrFpMode,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    bump: &'a Bump,
    child_cache_storage: &mut StateCacheStorage,
    action_cache_storage: &mut StateCacheStorage,
    sym_cache: &mut SymParentCache,
    parent_fp128: u128,
    parent_depth: u32,
    parent_avals: &[AVal<'a>],
    parent_static_avals: Option<&[AVal<'a>]>,
    parent_var_fps: Option<&[u128]>,
    next_vars: &[AVal<'a>],
    changed_vars: u128,
    label: String,
    next_state: State,
    stutter_ok_mask: &mut u64,
    stutter_bad_mask: &mut u64,
    next_var_fp_buf: &mut [u128],
    step_exit: StepExitGuard,
    pre_exit_states: &mut Vec<PreExitCandidate>,
    step_dispatched_remote: &HashSet<u128>,
    already_checked_inv: bool,
    has_invs: bool,
    pending_inv_err: &mut Option<PendingInvErr>,
) -> DispatchOutcome {
    shared.generated_count.fetch_add(1, Ordering::SeqCst);
    let mut fp_cache = child_cache_storage.session(bump);
    let (next_fp, _) = match compute_cluster_state_fp_fast(
        backed_eval,
        fast,
        fast_ctx,
        runtime,
        shared,
        bump,
        Some(&mut fp_cache),
        plan,
        next_vars,
        parent_static_avals,
        parent_var_fps,
        changed_vars,
        fp_mode,
        sym_cache,
        next_var_fp_buf,
    ) {
        Ok(res) => res,
        Err(err) => {
            if !check_pre_exit_invariants(
                plan,
                backed_eval,
                runtime,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_transition_error(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                &err,
            );
            return DispatchOutcome::Aborted;
        }
    };

    let next_state = if plan.resolved.view.is_none() {
        match canonicalize_state_lazy_sets(&next_state) {
            Ok(c) => c.into_owned(),
            Err(err) => {
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
        }
    } else {
        next_state
    };

    let owner = owner_for_fp(next_fp, plan.nodes.len());
    let next_depth = parent_depth.saturating_add(1);
    let self_node_u32 = u32::try_from(plan.node_id).unwrap_or(u32::MAX);
    if !flush_dirty_registers(runtime, shared, peer_clients, rt_handle) {
        return DispatchOutcome::Aborted;
    }
    if owner == plan.node_id {
        if already_checked_inv || !has_invs {
            if !fast_checks.action_props.is_empty() {
                let mut act_cache = action_cache_storage.session(bump);
                if let Some(quick) = check_fast_action_props(
                    fast,
                    fast_ctx,
                    bump,
                    Some(&mut act_cache),
                    &fast_checks.action_props,
                    parent_avals,
                    next_vars,
                    changed_vars,
                    stutter_ok_mask,
                    stutter_bad_mask,
                    Vec::new,
                ) {
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    if step_exit.triggered_locally() {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        return DispatchOutcome::StopClean;
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        quick,
                    );
                    return DispatchOutcome::Aborted;
                }
            }
            if plan.nodes.len() > 1
                && let Err(err) = check_state_encodable_with_lazy_fallback(
                    &next_state,
                    plan.resolved.view.is_some(),
                )
            {
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
            if !flush_dirty_registers(runtime, shared, peer_clients, rt_handle) {
                return DispatchOutcome::Aborted;
            }
            shared.ingest_state_with_inv(
                next_fp,
                parent_fp128,
                self_node_u32,
                next_depth,
                label,
                next_state,
                already_checked_inv,
            );
            return DispatchOutcome::Local;
        }

        let (is_new, needs_inv_check) = shared.admit_local_state(
            next_fp,
            parent_fp128,
            self_node_u32,
            next_depth,
            label.clone(),
            next_state.clone(),
            true,
        );
        if needs_inv_check {
            let distinct_now = i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX)
                .max(1);
            let max_d = shared.max_depth.load(Ordering::Relaxed).max(parent_depth);
            let queue_now =
                i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
            let fp_seed = next_state.fingerprint128().unwrap_or(0);
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(next_depth),
                diameter: i64::from(max_d).saturating_add(2),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(
                    runtime.rng_seed(),
                    fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let child_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: parent_fp128,
                extra_child: Some((label.clone(), &next_state)),
                incoming: Some(TlcActionInfo {
                    name: label.split(" line ").next().unwrap_or("").to_owned(),
                    span: None,
                    context: None,
                }),
                outgoing: None,
            };
            let child_trace_guard = TlcTraceGuard::push(&child_trace_prov);
            let local_exit_before = current_thread_tlc_exit_epoch();
            let mut inv_cache = child_cache_storage.session(bump);
            if let Some(quick) = check_fast_invariants(
                fast,
                fast_ctx,
                bump,
                &mut inv_cache,
                &fast_checks.invs,
                &fast_checks.box_invs,
                next_vars,
                if is_new { changed_vars } else { u128::MAX },
                false,
                Vec::new,
            ) {
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(next_fp);
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(next_fp);
                    return DispatchOutcome::StopClean;
                }
                if is_inv_type_err_violation(&quick) {
                    shared.mark_inv_checked(next_fp);
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: next_state,
                        violation: quick,
                    });
                    return DispatchOutcome::PendingInvErr;
                }
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return DispatchOutcome::Aborted;
            }
            if runtime.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            shared.mark_inv_checked(next_fp);
        } else if !fast_checks.action_props.is_empty() && !shared.wait_for_inv_checked(next_fp) {
            return DispatchOutcome::Aborted;
        }
        if !fast_checks.action_props.is_empty() {
            let mut act_cache = action_cache_storage.session(bump);
            if let Some(quick) = check_fast_action_props(
                fast,
                fast_ctx,
                bump,
                Some(&mut act_cache),
                &fast_checks.action_props,
                parent_avals,
                next_vars,
                changed_vars,
                stutter_ok_mask,
                stutter_bad_mask,
                Vec::new,
            ) {
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                if plan.checkpoint_dir.is_some() {
                    shared.record_checkpoint_extra_node(
                        next_fp,
                        parent_fp128,
                        self_node_u32,
                        next_depth,
                        label.clone(),
                        next_state.clone(),
                    );
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return DispatchOutcome::Aborted;
            }
        }
        if plan.nodes.len() > 1
            && let Err(err) =
                check_state_encodable_with_lazy_fallback(&next_state, plan.resolved.view.is_some())
        {
            if !check_pre_exit_invariants(
                plan,
                backed_eval,
                runtime,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_transition_error(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                &err,
            );
            return DispatchOutcome::Aborted;
        }
        if !flush_dirty_registers(runtime, shared, peer_clients, rt_handle) {
            return DispatchOutcome::Aborted;
        }
        if is_new {
            shared.enqueue_local_admitted(next_fp, next_depth, next_state);
        }
        return DispatchOutcome::Local;
    }

    let mut remote_inv_checked = already_checked_inv;
    if has_invs && !remote_inv_checked {
        if step_dispatched_remote.contains(&next_fp)
            || is_remote_candidate_inv_checked(peer_clients, rt_handle, next_fp, owner)
        {
            remote_inv_checked = true;
        } else {
            let fp_seed = next_state.fingerprint128().unwrap_or(0);
            let distinct_now = i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX)
                .max(1);
            let max_d = shared.max_depth.load(Ordering::Relaxed).max(parent_depth);
            let queue_now =
                i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
            let _cand_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(next_depth),
                diameter: i64::from(max_d).saturating_add(2),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(
                    runtime.rng_seed(),
                    fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let child_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: parent_fp128,
                extra_child: Some((label.clone(), &next_state)),
                incoming: Some(TlcActionInfo {
                    name: label.split(" line ").next().unwrap_or("").to_owned(),
                    span: None,
                    context: None,
                }),
                outgoing: None,
            };
            let child_trace_guard = TlcTraceGuard::push(&child_trace_prov);
            let inv_exit_before = current_thread_tlc_exit_epoch();
            let mut inv_cache = child_cache_storage.session(bump);
            if let Some(inv_quick) = check_fast_invariants(
                fast,
                fast_ctx,
                bump,
                &mut inv_cache,
                &fast_checks.invs,
                &fast_checks.box_invs,
                next_vars,
                changed_vars,
                false,
                Vec::new,
            ) {
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != inv_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        backed_eval,
                        runtime,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                if !step_dispatched_remote.contains(&next_fp)
                    && !is_remote_candidate_visited(peer_clients, rt_handle, next_fp, owner)
                {
                    shared.distinct_count.fetch_add(1, Ordering::SeqCst);
                }
                if plan.checkpoint_dir.is_some() {
                    shared.record_checkpoint_extra_node(
                        next_fp,
                        parent_fp128,
                        self_node_u32,
                        next_depth,
                        label.clone(),
                        next_state.clone(),
                    );
                }
                if is_inv_type_err_violation(&inv_quick) {
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: next_state,
                        violation: inv_quick,
                    });
                    return DispatchOutcome::PendingInvErr;
                }
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    inv_quick,
                );
                return DispatchOutcome::Aborted;
            }
            drop(child_trace_guard);
            if runtime.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            remote_inv_checked = true;
        }
    }
    if !fast_checks.action_props.is_empty() {
        let mut act_cache = action_cache_storage.session(bump);
        if let Some(quick) = check_fast_action_props(
            fast,
            fast_ctx,
            bump,
            Some(&mut act_cache),
            &fast_checks.action_props,
            parent_avals,
            next_vars,
            changed_vars,
            stutter_ok_mask,
            stutter_bad_mask,
            Vec::new,
        ) {
            if !check_pre_exit_invariants(
                plan,
                backed_eval,
                runtime,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_lazy_transition_violation(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                quick,
            );
            return DispatchOutcome::Aborted;
        }
    }

    let cctx = shared.codec_ctx();
    let encoded_state =
        match encode_state_with_ctx_opt(&next_state, &cctx, plan.resolved.view.is_some()) {
            Ok(bytes) => bytes,
            Err(err) => {
                if !check_pre_exit_invariants(
                    plan,
                    backed_eval,
                    runtime,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
        };
    if !flush_dirty_registers(runtime, shared, peer_clients, rt_handle) {
        return DispatchOutcome::Aborted;
    }
    route_remote_state(
        shared,
        outbound_txs,
        owner,
        OutgoingItem {
            fp128: next_fp,
            parent_fp128,
            parent_node: self_node_u32,
            depth: next_depth,
            action_label: label,
            encoded_state,
            skip_enqueue: false,
            inv_checked: remote_inv_checked,
            register_updates: Vec::new(),
        },
    );
    DispatchOutcome::Remote {
        fp128: next_fp,
        owner,
        inv_checked: remote_inv_checked,
    }
}
