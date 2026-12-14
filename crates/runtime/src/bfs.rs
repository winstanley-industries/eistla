//! Level-synchronous parallel BFS model checker using [`FpSet128`].
//!
//! Computes canonical 128-bit fingerprints via [`EvalContext::canonical_fp128`]
//! for `FpSet128` deduplication while storing un-permuted [`State`]s in the
//! exploration frontier and `ParentStore` for shortest counterexample traces.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use eistla_ir::{
    CheckOutcome, CheckStats, CoverageEntry, CoverageStats, DumpConfig, EvalContext, EvalError,
    EvalErrorKind, EvalResult, PropertyChecks, RunConfig, Span, SpecEvaluator, State, TraceState,
    Value, Violation, classify_cfg_checks_with_ctx, current_tlc_run_meta, eval_box_action_check,
};

use crate::checkpoint::{read_checkpoint, write_checkpoint};
use crate::dfid::run_dfid;
use crate::eval::{
    ResolvedSpec, check_assumptions, generate_init_dispatch, generate_next_dispatch_with,
    resolve_spec_directives_with_ctx,
};
use crate::fpset::FpSet128;
use crate::liveness::{StateGraph, check_liveness_exprs_with_assumptions};

pub struct ParentEntry {
    pub parent: u32,
    pub action_label: String,
    pub state: State,
}

struct DiscoveredChild {
    parent_id: u32,
    action_label: String,
    state: State,
    fp: u128,
}

struct LevelOutput {
    children: Vec<DiscoveredChild>,
    edges: Vec<(usize, u128, String)>,
    edge_targets: Vec<(usize, u128, State, String)>,
    dump_nodes: Vec<(u128, State, bool)>,
    dump_edges: Vec<(u128, u128, String)>,
    unpopped: Vec<u32>,
    generated: u64,
    popped: usize,
    violation: Option<Violation>,
    violations: Vec<Violation>,
    action_counts: HashMap<String, (Option<String>, u64, u64)>,
}

pub struct DumpCollector {
    nodes: Vec<(u128, State, bool)>,
    edges: Vec<(u128, u128, String)>,
}

impl Default for DumpCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl DumpCollector {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    pub fn record_node(&mut self, fp: u128, state: State, is_init: bool) {
        self.nodes.push((fp, state, is_init));
    }

    pub fn record_edge(&mut self, src_fp: u128, dst_fp: u128, label: String) {
        self.edges.push((src_fp, dst_fp, label));
    }
}

/// Creates or truncates `-userFile` (if configured) before model checking begins.
///
/// # Errors
///
/// Returns an error message if the parent directory or file cannot be created.
pub fn truncate_user_file(cfg: &RunConfig) -> Result<(), String> {
    if let Some(ref p) = cfg.user_file {
        let resolved = if p.is_relative() {
            cfg.work_dir.join(p)
        } else {
            p.clone()
        };
        if let Some(parent) = resolved.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create user output log directory {}: {e}",
                    parent.display()
                )
            })?;
        }
        File::create(&resolved).map_err(|e| {
            format!(
                "Failed to create user output log file {}: {e}",
                resolved.display()
            )
        })?;
    }
    Ok(())
}

#[must_use]
pub fn outcome_with_prior(
    reported: &[Violation],
    violation: Violation,
    stats: CheckStats,
) -> CheckOutcome {
    if reported.is_empty() {
        CheckOutcome::Violated(violation, stats)
    } else {
        CheckOutcome::ViolatedWithPrior(reported.to_vec(), violation, stats)
    }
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
#[allow(clippy::too_many_lines)]
pub fn run_bfs(eval: &dyn SpecEvaluator, ctx: &dyn EvalContext, cfg: &RunConfig) -> CheckOutcome {
    let start = Instant::now();
    if eistla_ir::current_tlc_run_meta().is_none_or(|m| m.user_file.is_none())
        && let Err(msg) = truncate_user_file(cfg)
    {
        return CheckOutcome::ConfigError(msg);
    }
    let spec = eval.spec();
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
    let effective_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let _meta_guard = eistla_ir::TlcRunMetaGuard::push(eistla_ir::TlcRunMeta::from_run_config(
        cfg,
        effective_deadlock,
    ));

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

    if let Some(max_depth) = cfg.dfid_max {
        return run_dfid(eval, ctx, cfg, &resolved, &checks, max_depth, &start);
    }

    let check_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let track_liveness = !checks.liveness.is_empty();
    let fpset = FpSet128::new();

    let mut parent_store: Vec<ParentEntry> = Vec::new();
    let mut frontier: Vec<u32> = Vec::new();
    let mut fp_to_id: HashMap<u128, usize> = HashMap::new();
    let mut liveness_init_ids: Vec<usize> = Vec::new();
    let mut liveness_init_states: Vec<State> = Vec::new();
    let mut liveness_edges: Vec<(usize, usize, String)> = Vec::new();
    let mut liveness_edge_targets: Vec<(usize, usize, State, String)> = Vec::new();
    let mut states_generated: u64 = 0;
    let mut init_generated: u64 = 0;
    let mut init_distinct: u64 = 0;
    let mut initial_max_depth: usize = 0;
    let mut recovered_info: Option<(u64, usize)> = None;
    let mut reported_violations: Vec<Violation> = Vec::new();
    let mut reported_keys: HashSet<String> = HashSet::new();
    let track_cov = cfg.coverage_mins.is_some();
    let mut cov_actions: BTreeMap<String, (Option<String>, u64, u64)> = BTreeMap::new();
    let mut dump_collector = cfg.dump.as_ref().map(|_| DumpCollector::new());

    let chkpt_dir: Option<PathBuf> = cfg.checkpoint_mins.map(|_| {
        let base = cfg
            .metadir
            .clone()
            .unwrap_or_else(|| cfg.work_dir.join("states"));
        let resolved_base = if base.is_relative() {
            cfg.work_dir.join(base)
        } else {
            base
        };
        resolved_base.join(format!("chkpt_{}", std::process::id()))
    });

    let mut recovered_dir_used: Option<std::path::PathBuf> = None;
    if let Some(ref rec_dir) = cfg.recover_dir {
        let resolved_rec = if rec_dir.is_relative() {
            cfg.work_dir.join(rec_dir)
        } else {
            rec_dir.clone()
        };
        let spec_arc = std::sync::Arc::new(eval.spec().clone());
        let shared_ctx = ctx.shared_context();
        match read_checkpoint(
            &resolved_rec,
            ctx.intern(),
            Some(&spec_arc),
            shared_ctx.as_ref(),
        ) {
            Ok(rec) => {
                for fp in rec.fps {
                    fpset.insert(fp);
                }
                parent_store = rec.parent_store;
                frontier = rec.frontier;
                states_generated = rec.states_generated;
                initial_max_depth = rec.max_depth;
                if track_liveness {
                    for (sid, entry) in parent_store.iter().enumerate() {
                        if let Ok(fp) = compute_state_fp(eval, ctx, &resolved, &entry.state) {
                            fp_to_id.insert(fp, sid);
                        }
                        if entry.parent == u32::MAX {
                            liveness_init_ids.push(sid);
                        }
                    }
                    liveness_edges = rec.liveness_edges;
                    liveness_edge_targets = rec.liveness_edge_targets;
                    liveness_init_states = rec.liveness_init_states;
                }
                recovered_info = Some((fpset.len(), frontier.len()));
                recovered_dir_used = Some(resolved_rec);
            }
            Err(msg) => {
                return CheckOutcome::Violated(
                    Violation::EvalFailure {
                        exit_code: 255,
                        message: msg,
                        trace: Vec::new(),
                    },
                    CheckStats {
                        duration_ms: duration_ms(&start),
                        ..CheckStats::default()
                    },
                );
            }
        }
    } else if let Some(outcome) = collect_initial_states(
        eval,
        ctx,
        cfg,
        &resolved,
        &checks,
        &fpset,
        &mut parent_store,
        &mut frontier,
        &mut fp_to_id,
        &mut liveness_init_ids,
        &mut liveness_init_states,
        &mut states_generated,
        &mut init_generated,
        &mut init_distinct,
        &mut reported_violations,
        &mut reported_keys,
        dump_collector.as_mut(),
        track_liveness,
        &start,
    ) {
        return outcome;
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
                states_generated,
                distinct_states: fpset.len(),
                queue_left: frontier.len(),
                max_depth: 0,
                states_checked: fpset.len(),
                duration_ms: duration_ms(&start),
                recovered: recovered_info,
                ..CheckStats::default()
            },
        );
    }

    let lncheck_default = cfg.lncheck == "default";
    let (states_generated, max_depth, queue_left) = if ctx.tlc_exit_requested() {
        (states_generated, initial_max_depth, frontier.len())
    } else {
        match run_bfs_loop(
            eval,
            ctx,
            cfg,
            &resolved,
            &checks,
            &fpset,
            &mut parent_store,
            &mut frontier,
            &mut fp_to_id,
            &liveness_init_ids,
            &liveness_init_states,
            &mut liveness_edges,
            &mut liveness_edge_targets,
            check_deadlock,
            track_liveness,
            lncheck_default,
            cfg.workers.max(1),
            states_generated,
            initial_max_depth,
            &mut reported_violations,
            &mut reported_keys,
            &mut cov_actions,
            dump_collector.as_mut(),
            chkpt_dir.as_deref(),
            recovered_info,
            &start,
        ) {
            Ok(res) => res,
            Err(outcome) => {
                if let Some(ref dc) = dump_collector
                    && let Some(ref dump_cfg) = cfg.dump
                {
                    let _ = write_dump_output(dump_cfg, cfg, &resolved, eval, ctx, dc);
                }
                return *outcome;
            }
        }
    };

    if let Some(meta) = current_tlc_run_meta() {
        meta.states_generated
            .store(states_generated, Ordering::Relaxed);
        let action_map: HashMap<String, i64> = cov_actions
            .iter()
            .map(|(k, (_, gen_c, _))| (k.clone(), i64::try_from(*gen_c).unwrap_or(i64::MAX)))
            .collect();
        meta.record_actions(&action_map);
    }

    if let Some(ref dc) = dump_collector
        && let Some(ref dump_cfg) = cfg.dump
        && let Err(msg) = write_dump_output(dump_cfg, cfg, &resolved, eval, ctx, dc)
    {
        return CheckOutcome::ConfigError(msg);
    }

    let coverage = if track_cov {
        Some(build_coverage_stats(
            init_generated,
            init_distinct,
            &cov_actions,
        ))
    } else {
        None
    };

    let final_stats = CheckStats {
        states_generated,
        distinct_states: fpset.len(),
        queue_left,
        max_depth,
        states_checked: fpset.len(),
        duration_ms: duration_ms(&start),
        dfid_mode: false,
        recovered: recovered_info,
        coverage,
    };

    if track_liveness {
        let graph = build_state_graph(
            &parent_store,
            liveness_init_ids,
            if chkpt_dir.is_some() {
                liveness_init_states.clone()
            } else {
                std::mem::take(&mut liveness_init_states)
            },
            &liveness_edges,
            &liveness_edge_targets,
            parent_store.len(),
        );
        if let Some(violation) = run_bfs_liveness_check(eval, ctx, &graph, &resolved, &checks) {
            if cfg.continue_on_error {
                record_violation_dedup(&mut reported_violations, &mut reported_keys, violation);
            } else {
                return outcome_with_prior(&reported_violations, violation, final_stats);
            }
        }
    }

    if let Some(violation) = check_postcondition(eval, ctx, &resolved, &final_stats) {
        return outcome_with_prior(&reported_violations, violation, final_stats);
    }

    if reported_violations.is_empty() {
        if let Some(ref cdir) = chkpt_dir
            && !cfg.cleanup
        {
            let fps = fpset.export_all();
            if let Err(msg) = write_checkpoint(
                cdir,
                states_generated,
                max_depth,
                &fps,
                &parent_store,
                &frontier,
                &liveness_edges,
                &liveness_edge_targets,
                &liveness_init_states,
                ctx.intern(),
            ) {
                return CheckOutcome::Violated(
                    Violation::EvalFailure {
                        exit_code: 255,
                        message: msg,
                        trace: Vec::new(),
                    },
                    final_stats,
                );
            }
        }
        if cfg.cleanup {
            if let Some(ref cdir) = chkpt_dir {
                let _ = fs::remove_dir_all(cdir);
            }
            if let Some(ref rdir) = recovered_dir_used {
                let _ = fs::remove_dir_all(rdir);
            }
        }
        CheckOutcome::Success(final_stats)
    } else {
        CheckOutcome::CompletedWithViolations(reported_violations, final_stats)
    }
}

#[must_use]
pub fn build_coverage_stats(
    init_generated: u64,
    init_distinct: u64,
    cov_actions: &BTreeMap<String, (Option<String>, u64, u64)>,
) -> CoverageStats {
    let mut entries = Vec::new();
    entries.push(CoverageEntry {
        name: "Init".to_owned(),
        location: None,
        generated: init_generated,
        distinct: init_distinct,
    });
    for (name, (loc, gen_c, dist_c)) in cov_actions {
        entries.push(CoverageEntry {
            name: name.clone(),
            location: loc.clone(),
            generated: *gen_c,
            distinct: *dist_c,
        });
    }
    CoverageStats { entries }
}

#[must_use]
pub fn violation_dedup_key(v: &Violation) -> String {
    match v {
        Violation::Invariant { name, .. } => format!("inv:{name}"),
        Violation::ActionProperty { label, .. } => format!("act:{label}"),
        Violation::Deadlock { .. } => "deadlock".to_owned(),
        Violation::Temporal { names, .. } => format!("temp:{}", names.join(",")),
        Violation::AssumptionFalse { .. } => "assume".to_owned(),
        Violation::AssumptionEvalError { message, .. } => format!("assume_err:{message}"),
        Violation::AssertFailure { message, .. } => format!("assert:{message}"),
        Violation::EvalFailure { message, .. } => format!("eval:{message}"),
    }
}

pub fn record_violation_dedup<S: std::hash::BuildHasher>(
    list: &mut Vec<Violation>,
    keys: &mut HashSet<String, S>,
    v: Violation,
) -> bool {
    let key = violation_dedup_key(&v);
    if keys.insert(key) {
        list.push(v);
        true
    } else {
        false
    }
}

/// Writes `-dump` state-space output to disk.
///
/// # Errors
///
/// Returns an error message if creating or writing the file fails or `VIEW` evaluation errors.
pub fn write_dump_output(
    dump: &DumpConfig,
    cfg: &RunConfig,
    resolved: &ResolvedSpec,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    dc: &DumpCollector,
) -> Result<(), String> {
    let path = if dump.path.is_relative() {
        cfg.work_dir.join(&dump.path)
    } else {
        dump.path.clone()
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create dump directory {}: {e}", parent.display()))?;
    }
    let file = File::create(&path)
        .map_err(|e| format!("Failed to create dump file {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    let intern = ctx.intern();
    let spec = eval.spec();
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());

    let format_state_body = |state: &State| -> Result<String, String> {
        if cfg.use_view
            && let Some(view_op) = resolved.view
        {
            let val = eval
                .eval_op(ctx, view_op, &state.0, None, false, &[])
                .map_err(|e| e.message())?;
            return Ok(val.format_tla_with_terse(intern, cfg.terse));
        }
        let mut s = String::new();
        if spec.vars.len() == 1 {
            let _ = write!(
                s,
                "{} = {}",
                spec.vars[0].name,
                state.0[0].format_tla_with_terse(intern, cfg.terse)
            );
        } else {
            for (idx, var) in spec.vars.iter().enumerate() {
                if idx > 0 {
                    s.push('\n');
                }
                let _ = write!(
                    s,
                    "/\\ {} = {}",
                    var.name,
                    state.0[idx].format_tla_with_terse(intern, cfg.terse)
                );
            }
        }
        Ok(s)
    };

    if dump.is_dot {
        writeln!(w, "strict digraph DiskGraph {{").map_err(|e| e.to_string())?;
        for (fp, state, is_init) in &dc.nodes {
            let body = format_state_body(state)?;
            let escaped = body
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n");
            if *is_init {
                writeln!(w, "  \"{fp}\" [label=\"{escaped}\", style = filled];")
                    .map_err(|e| e.to_string())?;
            } else {
                writeln!(w, "  \"{fp}\" [label=\"{escaped}\"];").map_err(|e| e.to_string())?;
            }
        }
        for (src, dst, lbl) in &dc.edges {
            let escaped_lbl = lbl.replace('\\', "\\\\").replace('"', "\\\"");
            let mut attrs = Vec::new();
            if dump.action_labels {
                attrs.push(format!("label=\"{escaped_lbl}\""));
            }
            if dump.colorize {
                attrs.push("color=\"black\"".to_owned());
                attrs.push("fontcolor=\"black\"".to_owned());
            }
            if attrs.is_empty() {
                writeln!(w, "  \"{src}\" -> \"{dst}\";").map_err(|e| e.to_string())?;
            } else {
                writeln!(w, "  \"{src}\" -> \"{dst}\" [{}];", attrs.join(","))
                    .map_err(|e| e.to_string())?;
            }
        }
        writeln!(w, "}}").map_err(|e| e.to_string())?;
    } else {
        for (idx, (_, state, _)) in dc.nodes.iter().enumerate() {
            let num = idx + 1;
            let body = format_state_body(state)?;
            writeln!(w, "State {num}:").map_err(|e| e.to_string())?;
            writeln!(w, "{body}").map_err(|e| e.to_string())?;
            writeln!(w).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn run_bfs_liveness_check(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    graph: &StateGraph,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
) -> Option<Violation> {
    match check_liveness_exprs_with_assumptions(
        eval,
        ctx,
        graph,
        &resolved.fairness,
        &resolved.quantified_fairness,
        &resolved.temporal_assumptions,
        &checks.liveness_exprs,
    ) {
        Ok(violation) => violation,
        Err(err) => Some(eval_err_to_violation(&err, 77, false, Vec::new())),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_bfs_loop(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &mut Vec<ParentEntry>,
    frontier: &mut Vec<u32>,
    fp_to_id: &mut HashMap<u128, usize>,
    liveness_init_ids: &[usize],
    liveness_init_states: &[State],
    liveness_edges: &mut Vec<(usize, usize, String)>,
    liveness_edge_targets: &mut Vec<(usize, usize, State, String)>,
    check_deadlock: bool,
    track_liveness: bool,
    lncheck_default: bool,
    num_workers: usize,
    mut states_generated: u64,
    initial_max_depth: usize,
    reported_violations: &mut Vec<Violation>,
    reported_keys: &mut HashSet<String>,
    cov_actions: &mut BTreeMap<String, (Option<String>, u64, u64)>,
    mut dump_collector: Option<&mut DumpCollector>,
    chkpt_dir: Option<&std::path::Path>,
    recovered_info: Option<(u64, usize)>,
    start: &Instant,
) -> Result<(u64, usize, usize), Box<CheckOutcome>> {
    const MIN_LNCHECK_STATES: usize = 1024;
    const LNCHECK_MIN_INTERVAL: Duration = Duration::from_millis(200);
    let mut max_depth: usize = initial_max_depth;
    let mut next_lncheck_states: usize = MIN_LNCHECK_STATES;
    let mut last_lncheck = Instant::now();
    let mut worker_regs: Vec<HashMap<i64, Value>> = vec![HashMap::new(); num_workers.max(1)];
    let mut last_chkpt = Instant::now();
    let collect_dump = dump_collector.is_some();

    while !frontier.is_empty() {
        if ctx.tlc_exit_requested() {
            return Ok((states_generated, max_depth, frontier.len()));
        }
        let prev_frontier_len = frontier.len();
        let outputs = expand_level(
            eval,
            ctx,
            resolved,
            checks,
            fpset,
            parent_store,
            frontier,
            max_depth,
            check_deadlock,
            track_liveness,
            cfg.continue_on_error,
            collect_dump,
            num_workers,
            &mut worker_regs,
        );

        let mut next_frontier = Vec::new();
        let mut unpopped_frontier = Vec::new();
        let mut pending_edges: Vec<(usize, u128, String)> = Vec::new();
        let mut pending_edge_targets: Vec<(usize, u128, State, String)> = Vec::new();
        let mut first_violation: Option<Violation> = None;
        let mut total_popped = 0usize;

        for out in outputs {
            states_generated += out.generated;
            total_popped += out.popped;
            unpopped_frontier.extend(out.unpopped);
            if first_violation.is_none() && out.violation.is_some() {
                first_violation = out.violation;
            }
            for v in out.violations {
                record_violation_dedup(reported_violations, reported_keys, v);
            }
            for (act_name, (loc, gen_c, dist_c)) in out.action_counts {
                let entry = cov_actions.entry(act_name).or_insert_with(|| (loc, 0, 0));
                entry.1 += gen_c;
                entry.2 += dist_c;
            }
            if let Some(ref mut dc) = dump_collector {
                for (fp, st, is_init) in out.dump_nodes {
                    dc.record_node(fp, st, is_init);
                }
                for (src_fp, dst_fp, lbl) in out.dump_edges {
                    dc.record_edge(src_fp, dst_fp, lbl);
                }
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
            if let Some(cdir) = chkpt_dir {
                let mut rem_frontier = unpopped_frontier;
                rem_frontier.extend(&next_frontier);
                if !rem_frontier.is_empty() {
                    let fps = fpset.export_all();
                    if let Err(msg) = write_checkpoint(
                        cdir,
                        states_generated,
                        max_depth,
                        &fps,
                        parent_store,
                        &rem_frontier,
                        liveness_edges,
                        liveness_edge_targets,
                        liveness_init_states,
                        ctx.intern(),
                    ) {
                        eprintln!("Error: {msg}");
                    }
                }
            }
            return Err(Box::new(outcome_with_prior(
                reported_violations,
                violation,
                CheckStats {
                    states_generated,
                    distinct_states: fpset.len(),
                    queue_left: next_frontier.len(),
                    max_depth,
                    states_checked: fpset.len(),
                    duration_ms: duration_ms(start),
                    recovered: recovered_info,
                    coverage: cfg
                        .coverage_mins
                        .map(|_| build_coverage_stats(0, 0, cov_actions)),
                    ..CheckStats::default()
                },
            )));
        }

        if track_liveness {
            for (src_id, dst_fp, label) in pending_edges {
                if let Some(&dst_id) = fp_to_id.get(&dst_fp) {
                    liveness_edges.push((src_id, dst_id, label));
                }
            }
            for (src_id, dst_fp, target_state, label) in pending_edge_targets {
                if let Some(&dst_id) = fp_to_id.get(&dst_fp) {
                    liveness_edge_targets.push((src_id, dst_id, target_state, label));
                }
            }
        }

        if !next_frontier.is_empty() {
            max_depth += 1;
        }
        *frontier = next_frontier;
        if let Some(cdir) = chkpt_dir
            && let Some(mins) = cfg.checkpoint_mins
            && mins > 0
            && last_chkpt.elapsed() >= Duration::from_secs(u64::try_from(mins).unwrap_or(1) * 60)
        {
            let fps = fpset.export_all();
            if let Err(msg) = write_checkpoint(
                cdir,
                states_generated,
                max_depth,
                &fps,
                parent_store,
                frontier,
                liveness_edges,
                liveness_edge_targets,
                liveness_init_states,
                ctx.intern(),
            ) {
                return Err(Box::new(outcome_with_prior(
                    reported_violations,
                    Violation::EvalFailure {
                        exit_code: 255,
                        message: msg,
                        trace: Vec::new(),
                    },
                    CheckStats {
                        states_generated,
                        distinct_states: fpset.len(),
                        queue_left: frontier.len(),
                        max_depth,
                        states_checked: fpset.len(),
                        duration_ms: duration_ms(start),
                        recovered: recovered_info,
                        ..CheckStats::default()
                    },
                )));
            }
            last_chkpt = Instant::now();
        }
        if ctx.tlc_exit_requested() {
            let unpopped = prev_frontier_len.saturating_sub(total_popped);
            return Ok((states_generated, max_depth, unpopped + frontier.len()));
        }
        if track_liveness && lncheck_default && !frontier.is_empty() {
            let expanded_end = parent_store.len().saturating_sub(frontier.len());
            if expanded_end > 0
                && expanded_end >= next_lncheck_states
                && last_lncheck.elapsed() >= LNCHECK_MIN_INTERVAL
            {
                last_lncheck = Instant::now();
                let closed_inits: Vec<usize> = liveness_init_ids
                    .iter()
                    .copied()
                    .filter(|&id| id < expanded_end)
                    .collect();
                let partial_graph = build_state_graph(
                    parent_store,
                    closed_inits,
                    liveness_init_states.to_vec(),
                    liveness_edges,
                    liveness_edge_targets,
                    expanded_end,
                );
                if let Some(violation) =
                    run_bfs_liveness_check(eval, ctx, &partial_graph, resolved, checks)
                {
                    return Err(Box::new(outcome_with_prior(
                        reported_violations,
                        violation,
                        CheckStats {
                            states_generated,
                            distinct_states: fpset.len(),
                            queue_left: frontier.len(),
                            max_depth,
                            states_checked: fpset.len(),
                            duration_ms: duration_ms(start),
                            recovered: recovered_info,
                            ..CheckStats::default()
                        },
                    )));
                }
                next_lncheck_states = expanded_end.saturating_mul(2).max(expanded_end + 1);
            }
        }
    }
    Ok((states_generated, max_depth, 0))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn collect_initial_states(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &mut Vec<ParentEntry>,
    frontier: &mut Vec<u32>,
    fp_to_id: &mut HashMap<u128, usize>,
    liveness_init_ids: &mut Vec<usize>,
    liveness_init_states: &mut Vec<State>,
    states_generated: &mut u64,
    init_generated: &mut u64,
    init_distinct: &mut u64,
    reported_violations: &mut Vec<Violation>,
    reported_keys: &mut HashSet<String>,
    mut dump_collector: Option<&mut DumpCollector>,
    track_liveness: bool,
    start: &Instant,
) -> Option<CheckOutcome> {
    if !resolved.has_init {
        return None;
    }
    let init_states = {
        let _scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
        match generate_init_dispatch(eval, ctx, resolved) {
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
        }
    };

    for s0 in init_states {
        *states_generated += 1;
        *init_generated += 1;
        let trace_init = vec![TraceState {
            action_label: "Initial predicate".to_owned(),
            state: s0.clone(),
        }];

        let s0_fp_seed = s0.fingerprint128().unwrap_or(0);
        {
            struct InitTraceProvider<'a> {
                state: &'a State,
            }
            impl eistla_ir::TlcTraceProvider for InitTraceProvider<'_> {
                fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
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
            let init_prov = InitTraceProvider { state: &s0 };
            let _init_trace = eistla_ir::TlcTraceGuard::push(&init_prov);
            let _inv_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: i64::try_from(fpset.len().saturating_add(1)).unwrap_or(i64::MAX),
                queue: i64::try_from(frontier.len().saturating_add(1)).unwrap_or(i64::MAX),
                rng_state: Some(crate::eval::mix_state_rng_seed(
                    ctx.rng_seed(),
                    s0_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });

            if cfg.continue_on_error {
                for (prop_name, init_expr, span) in &checks.init_checks {
                    match eval_bool_hir(eval, ctx, init_expr, &s0, *span) {
                        Ok(true) => {}
                        Ok(false) => {
                            record_violation_dedup(
                                reported_violations,
                                reported_keys,
                                Violation::ActionProperty {
                                    label: prop_name.clone(),
                                    span: Some(*span),
                                    in_init: true,
                                    trace: trace_init.clone(),
                                },
                            );
                        }
                        Err(err) => {
                            return Some(outcome_with_prior(
                                reported_violations,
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
                }
                let (vs, fatal) =
                    check_state_invariants_all(eval, ctx, checks, &s0, true, &trace_init);
                for v in vs {
                    record_violation_dedup(reported_violations, reported_keys, v);
                }
                if let Some(f) = fatal {
                    return Some(outcome_with_prior(
                        reported_violations,
                        f,
                        CheckStats {
                            states_generated: *states_generated,
                            distinct_states: fpset.len(),
                            duration_ms: duration_ms(start),
                            ..CheckStats::default()
                        },
                    ));
                }
            } else if let Some(violation) =
                check_init_props_and_invariants(eval, ctx, checks, &s0, &trace_init)
            {
                return Some(outcome_with_prior(
                    reported_violations,
                    violation,
                    CheckStats {
                        states_generated: *states_generated,
                        distinct_states: fpset.len(),
                        duration_ms: duration_ms(start),
                        ..CheckStats::default()
                    },
                ));
            }

            match eval_all_state_constraints(eval, ctx, resolved, &s0) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(err) => {
                    return Some(outcome_with_prior(
                        reported_violations,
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
        }

        let fp = match compute_state_fp(eval, ctx, resolved, &s0) {
            Ok(fp) => fp,
            Err(err) => {
                return Some(outcome_with_prior(
                    reported_violations,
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

        if track_liveness {
            liveness_init_states.push(s0.clone());
        }
        if !fpset.insert(fp) {
            continue;
        }
        *init_distinct += 1;

        let sid = u32::try_from(parent_store.len()).expect("state count fits u32");
        if track_liveness {
            fp_to_id.insert(fp, sid as usize);
            liveness_init_ids.push(sid as usize);
        }
        if let Some(ref mut dc) = dump_collector {
            dc.record_node(fp, s0.clone(), true);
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

/// Evaluates `POSTCONDITION` against global model-checking statistics.
#[must_use]
pub fn check_postcondition(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    stats: &CheckStats,
) -> Option<Violation> {
    let post_op = resolved.postcondition?;
    let diameter = if stats.distinct_states > 0 {
        i64::try_from(stats.max_depth.saturating_add(1)).unwrap_or(i64::MAX)
    } else {
        0
    };
    let _post_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
        level: i64::try_from(stats.max_depth).unwrap_or(i64::MAX),
        diameter,
        distinct: i64::try_from(stats.distinct_states).unwrap_or(i64::MAX),
        queue: i64::try_from(stats.queue_left).unwrap_or(i64::MAX),
        rng_state: None,
    });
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

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools
)]
fn expand_level(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &[ParentEntry],
    frontier: &[u32],
    depth: usize,
    check_deadlock: bool,
    track_liveness: bool,
    continue_on_error: bool,
    collect_dump: bool,
    num_workers: usize,
    worker_regs: &mut [HashMap<i64, Value>],
) -> Vec<LevelOutput> {
    if num_workers <= 1 || frontier.len() < 4 {
        let abort = AtomicBool::new(false);
        let mut out = expand_range(
            eval,
            ctx,
            resolved,
            checks,
            fpset,
            parent_store,
            frontier,
            depth,
            0..frontier.len(),
            check_deadlock,
            track_liveness,
            continue_on_error,
            collect_dump,
            &abort,
        );
        if out.popped < frontier.len() {
            out.unpopped.extend_from_slice(&frontier[out.popped..]);
        }
        return vec![out];
    }

    let cursor = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let chunk = (frontier.len() / (num_workers * 8)).clamp(1, 64);
    let outputs = Mutex::new(Vec::with_capacity(num_workers));
    let actual_workers = num_workers.min(frontier.len()).min(worker_regs.len());
    let run_meta = eistla_ir::current_tlc_run_meta();

    std::thread::scope(|s| {
        for w_regs in worker_regs.iter_mut().take(actual_workers) {
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(s, || {
                    let _meta_guard = run_meta.clone().map(eistla_ir::TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
                    let reg_guard = crate::eval::TlcWorkerRegGuard::enter(std::mem::take(w_regs));
                    let mut local = LevelOutput {
                        children: Vec::new(),
                        edges: Vec::new(),
                        edge_targets: Vec::new(),
                        dump_nodes: Vec::new(),
                        dump_edges: Vec::new(),
                        unpopped: Vec::new(),
                        generated: 0,
                        popped: 0,
                        violation: None,
                        violations: Vec::new(),
                        action_counts: HashMap::new(),
                    };
                    loop {
                        if abort.load(Ordering::Relaxed) || ctx.tlc_exit_requested() {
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
                            depth,
                            start..end,
                            check_deadlock,
                            track_liveness,
                            continue_on_error,
                            collect_dump,
                            &abort,
                        );
                        local.generated += sub.generated;
                        local.popped += sub.popped;
                        let sub_unpopped_start = start + sub.popped;
                        if sub_unpopped_start < end {
                            local
                                .unpopped
                                .extend_from_slice(&frontier[sub_unpopped_start..end]);
                        }
                        local.children.extend(sub.children);
                        local.edges.extend(sub.edges);
                        local.edge_targets.extend(sub.edge_targets);
                        local.dump_nodes.extend(sub.dump_nodes);
                        local.dump_edges.extend(sub.dump_edges);
                        local.unpopped.extend(sub.unpopped);
                        local.violations.extend(sub.violations);
                        for (k, (loc, gen_c, dist_c)) in sub.action_counts {
                            let e = local.action_counts.entry(k).or_insert_with(|| (loc, 0, 0));
                            e.1 += gen_c;
                            e.2 += dist_c;
                        }
                        if sub.violation.is_some() {
                            local.violation = sub.violation;
                            abort.store(true, Ordering::Release);
                            break;
                        }
                    }
                    *w_regs = reg_guard.finish();
                    outputs.lock().expect("worker mutex poisoned").push(local);
                })
                .expect("failed to spawn BFS worker thread");
        }
    });

    let mut all_outputs = outputs.into_inner().expect("worker mutex poisoned");
    let claimed = cursor.load(Ordering::Acquire).min(frontier.len());
    if claimed < frontier.len()
        && let Some(first_out) = all_outputs.first_mut()
    {
        first_out.unpopped.extend_from_slice(&frontier[claimed..]);
    }
    all_outputs
}

struct BfsTraceProvider<'a> {
    parent_store: &'a [ParentEntry],
    parent_sid: u32,
    extra_child: Option<(String, &'a State)>,
    incoming: Option<eistla_ir::TlcActionInfo>,
    outgoing: Option<eistla_ir::TlcActionInfo>,
}

impl eistla_ir::TlcTraceProvider for BfsTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        let mut tr = reconstruct_trace(self.parent_store, self.parent_sid);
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
        let tr = self.current_trace().ok()?;
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for step in &tr {
            if step.action_label != "Initial predicate" {
                let name = step
                    .action_label
                    .split(" line ")
                    .next()
                    .unwrap_or(&step.action_label);
                if !name.is_empty() {
                    *counts.entry(name.to_owned()).or_insert(0) += 1;
                }
            }
        }
        Some(counts.into_iter().collect())
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools
)]
fn expand_range(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    checks: &PropertyChecks,
    fpset: &FpSet128,
    parent_store: &[ParentEntry],
    frontier: &[u32],
    depth: usize,
    range: std::ops::Range<usize>,
    check_deadlock: bool,
    track_liveness: bool,
    continue_on_error: bool,
    collect_dump: bool,
    abort: &AtomicBool,
) -> LevelOutput {
    let mut out = LevelOutput {
        children: Vec::new(),
        edges: Vec::new(),
        edge_targets: Vec::new(),
        dump_nodes: Vec::new(),
        dump_edges: Vec::new(),
        unpopped: Vec::new(),
        generated: 0,
        popped: 0,
        violation: None,
        violations: Vec::new(),
        action_counts: HashMap::new(),
    };
    let spec = eval.spec();
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());

    for idx in range {
        if abort.load(Ordering::Relaxed) || ctx.tlc_exit_requested() {
            break;
        }
        out.popped += 1;
        let sid = frontier[idx];
        let state = &parent_store[sid as usize].state;
        let parent_fp = state.fingerprint128().unwrap_or(0);
        let parent_dump_fp = if collect_dump {
            compute_state_fp(eval, ctx, resolved, state).unwrap_or(parent_fp)
        } else {
            0
        };
        let next_lvl = i64::try_from(depth + 1).unwrap_or(i64::MAX);
        let _next_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
            level: next_lvl,
            diameter: next_lvl,
            distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
            queue: i64::try_from(frontier.len().saturating_sub(idx + 1)).unwrap_or(i64::MAX),
            rng_state: Some(crate::eval::mix_state_rng_seed(
                ctx.rng_seed(),
                parent_fp,
                0,
            )),
        });

        let has_constraints = !resolved.action_constraints.is_empty()
            || !resolved.constraints.is_empty()
            || resolved.type_constraint.is_some();
        let parent_act_name = parent_store[sid as usize]
            .action_label
            .split(" line ")
            .next()
            .unwrap_or("")
            .to_owned();
        let parent_action = eistla_ir::TlcActionInfo {
            name: parent_act_name,
            span: None,
            context: None,
        };
        let parent_trace_prov = BfsTraceProvider {
            parent_store,
            parent_sid: sid,
            extra_child: None,
            incoming: Some(parent_action.clone()),
            outgoing: None,
        };
        let _parent_trace_guard = eistla_ir::TlcTraceGuard::push(&parent_trace_prov);
        let mut any_transition = false;
        let mut aborted_mid_state = false;
        let mut pending_inv_err: Option<Violation> = None;
        let exit_before = ctx.tlc_exit_requested();
        let initial_gen_exit_epoch = eistla_ir::current_thread_tlc_exit_epoch();
        let mut gen_exit_epoch = initial_gen_exit_epoch;
        let next_res = generate_next_dispatch_with(eval, ctx, resolved, state, &mut |tr| {
            let cur_gen_epoch = eistla_ir::current_thread_tlc_exit_epoch();
            let this_tr_triggered_exit = cur_gen_epoch != gen_exit_epoch;
            gen_exit_epoch = cur_gen_epoch;
            let local_exit_suppress = || {
                exit_before
                    || this_tr_triggered_exit
                    || eistla_ir::current_thread_tlc_exit_epoch() != cur_gen_epoch
            };
            if abort.load(Ordering::Relaxed) || out.violation.is_some() {
                if out.violation.is_none() {
                    aborted_mid_state = true;
                }
                return Ok(false);
            }
            if !continue_on_error && let Some(mut first_v) = pending_inv_err.take() {
                if let Some(second_v) =
                    check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, Vec::new)
                    && is_inv_type_err_violation(&second_v)
                {
                    if let Violation::EvalFailure { exit_code, .. } = &mut first_v {
                        *exit_code = 75;
                    }
                    out.violation = Some(first_v);
                    abort.store(true, Ordering::Release);
                    return Ok(false);
                }
                pending_inv_err = Some(first_v);
                return Ok(true);
            }
            any_transition = true;
            let child_fp_seed = tr.state.fingerprint128().unwrap_or(0);
            let _child_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                level: next_lvl,
                diameter: next_lvl.saturating_add(1),
                distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
                queue: i64::try_from(frontier.len().saturating_sub(idx + 1) + out.children.len())
                    .unwrap_or(i64::MAX),
                rng_state: Some(crate::eval::mix_state_rng_seed(
                    ctx.rng_seed(),
                    child_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let make_label =
                || format_action_label(tr.action_name.as_deref(), tr.span, &spec.module_names);
            let tr_action = eistla_ir::TlcActionInfo {
                name: tr.action_name.clone().unwrap_or_default(),
                span: tr.span,
                context: None,
            };
            let action_trace_prov = BfsTraceProvider {
                parent_store,
                parent_sid: sid,
                extra_child: None,
                incoming: Some(parent_action.clone()),
                outgoing: Some(tr_action.clone()),
            };
            let _action_trace_guard = eistla_ir::TlcTraceGuard::push(&action_trace_prov);

            out.generated += 1;
            let act_key = tr.action_name.clone().unwrap_or_else(|| "Next".to_owned());
            let act_loc = tr.span.map(|s| s.format_tlc(&spec.module_names));
            {
                let e = out
                    .action_counts
                    .entry(act_key.clone())
                    .or_insert_with(|| (act_loc, 0, 0));
                e.1 += 1;
            }
            if has_constraints {
                let mut in_model = true;
                match eval_action_constraints(
                    eval,
                    ctx,
                    &resolved.action_constraints,
                    state,
                    &tr.state,
                ) {
                    Ok(true) => {}
                    Ok(false) => in_model = false,
                    Err(err) => {
                        if local_exit_suppress() {
                            return Ok(false);
                        }
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        let code = constraint_err_code(&err);
                        out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                        abort.store(true, Ordering::Release);
                        return Ok(false);
                    }
                }

                if in_model {
                    match eval_all_state_constraints(eval, ctx, resolved, &tr.state) {
                        Ok(true) => {}
                        Ok(false) => in_model = false,
                        Err(err) => {
                            if local_exit_suppress() {
                                return Ok(false);
                            }
                            let mut trace = reconstruct_trace(parent_store, sid);
                            trace.push(TraceState {
                                action_label: make_label(),
                                state: tr.state,
                            });
                            let code = constraint_err_code(&err);
                            out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                            abort.store(true, Ordering::Release);
                            return Ok(false);
                        }
                    }
                }

                if !in_model {
                    let child_trace_prov = BfsTraceProvider {
                        parent_store,
                        parent_sid: sid,
                        extra_child: Some((make_label(), &tr.state)),
                        incoming: Some(tr_action.clone()),
                        outgoing: None,
                    };
                    let child_trace_guard = eistla_ir::TlcTraceGuard::push(&child_trace_prov);
                    if continue_on_error {
                        let mut child_trace = reconstruct_trace(parent_store, sid);
                        child_trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state.clone(),
                        });
                        let (vs, fatal) = check_state_invariants_all(
                            eval,
                            ctx,
                            checks,
                            &tr.state,
                            false,
                            &child_trace,
                        );
                        out.violations.extend(vs);
                        if let Some(mut f) = fatal {
                            drop(child_trace_guard);
                            if is_inv_type_err_violation(&f) {
                                if let Some(mut first_v) = pending_inv_err.take() {
                                    if let Violation::EvalFailure { exit_code, .. } = &mut first_v {
                                        *exit_code = 75;
                                    }
                                    out.violation = Some(first_v);
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                                if let Violation::EvalFailure { exit_code, .. } = &mut f {
                                    *exit_code = 255;
                                }
                                pending_inv_err = Some(f);
                                return Ok(true);
                            }
                            out.violation = Some(f);
                            abort.store(true, Ordering::Release);
                            return Ok(false);
                        }
                    } else if let Some(violation) =
                        check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, || {
                            let mut child_trace = reconstruct_trace(parent_store, sid);
                            child_trace.push(TraceState {
                                action_label: make_label(),
                                state: tr.state.clone(),
                            });
                            child_trace
                        })
                    {
                        drop(child_trace_guard);
                        if local_exit_suppress() {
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
                    drop(child_trace_guard);
                    for prop in &checks.action_props {
                        match eval_box_action_check(eval, ctx, prop, state, &tr.state) {
                            Ok(true) => {}
                            Ok(false) => {
                                if local_exit_suppress() {
                                    return Ok(false);
                                }
                                let mut trace = reconstruct_trace(parent_store, sid);
                                trace.push(TraceState {
                                    action_label: make_label(),
                                    state: tr.state.clone(),
                                });
                                let v = Violation::ActionProperty {
                                    label: prop.display_label.clone(),
                                    span: prop.span,
                                    in_init: false,
                                    trace,
                                };
                                if continue_on_error {
                                    out.violations.push(v);
                                } else {
                                    out.violation = Some(v);
                                    abort.store(true, Ordering::Release);
                                    return Ok(false);
                                }
                            }
                            Err(err) => {
                                if local_exit_suppress() {
                                    return Ok(false);
                                }
                                let mut trace = reconstruct_trace(parent_store, sid);
                                trace.push(TraceState {
                                    action_label: make_label(),
                                    state: tr.state,
                                });
                                let code = action_prop_eval_err_code(&err);
                                out.violation =
                                    Some(eval_err_to_violation(&err, code, false, trace));
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                        }
                    }
                    return Ok(true);
                }
            }

            let fp = match compute_state_fp(eval, ctx, resolved, &tr.state) {
                Ok(fp) => fp,
                Err(err) => {
                    if local_exit_suppress() {
                        return Ok(false);
                    }
                    let mut trace = reconstruct_trace(parent_store, sid);
                    trace.push(TraceState {
                        action_label: make_label(),
                        state: tr.state,
                    });
                    out.violation = Some(eval_err_to_violation(&err, 75, false, trace));
                    abort.store(true, Ordering::Release);
                    return Ok(false);
                }
            };

            if track_liveness {
                let lbl = make_label();
                out.edges.push((sid as usize, fp, lbl.clone()));
                if resolved.view.is_some() || !ctx.symmetry_perms().is_empty() {
                    out.edge_targets
                        .push((sid as usize, fp, tr.state.clone(), lbl));
                }
            }
            if collect_dump {
                out.dump_edges.push((parent_dump_fp, fp, make_label()));
            }

            let is_new = fpset.insert(fp);
            if is_new {
                if collect_dump {
                    out.dump_nodes.push((fp, tr.state.clone(), false));
                }
                if let Some(e) = out.action_counts.get_mut(&act_key) {
                    e.2 += 1;
                }
                let _inv_scope = crate::eval::TlcScopeGuard::push(crate::eval::TlcScopeState {
                    level: next_lvl,
                    diameter: next_lvl.saturating_add(1),
                    distinct: i64::try_from(fpset.len()).unwrap_or(i64::MAX),
                    queue: i64::try_from(
                        frontier.len().saturating_sub(idx + 1) + out.children.len(),
                    )
                    .unwrap_or(i64::MAX),
                    rng_state: Some(crate::eval::mix_state_rng_seed(
                        ctx.rng_seed(),
                        child_fp_seed,
                        0xA5A5_5A5A_u64,
                    )),
                });
                let child_trace_prov = BfsTraceProvider {
                    parent_store,
                    parent_sid: sid,
                    extra_child: Some((make_label(), &tr.state)),
                    incoming: Some(tr_action.clone()),
                    outgoing: None,
                };
                let child_trace_guard = eistla_ir::TlcTraceGuard::push(&child_trace_prov);
                if continue_on_error {
                    let mut child_trace = reconstruct_trace(parent_store, sid);
                    child_trace.push(TraceState {
                        action_label: make_label(),
                        state: tr.state.clone(),
                    });
                    let (vs, fatal) = check_state_invariants_all(
                        eval,
                        ctx,
                        checks,
                        &tr.state,
                        false,
                        &child_trace,
                    );
                    out.violations.extend(vs);
                    if let Some(mut f) = fatal {
                        drop(child_trace_guard);
                        if is_inv_type_err_violation(&f) {
                            if let Some(mut first_v) = pending_inv_err.take() {
                                if let Violation::EvalFailure { exit_code, .. } = &mut first_v {
                                    *exit_code = 75;
                                }
                                out.violation = Some(first_v);
                                abort.store(true, Ordering::Release);
                                return Ok(false);
                            }
                            if let Violation::EvalFailure { exit_code, .. } = &mut f {
                                *exit_code = 255;
                            }
                            pending_inv_err = Some(f);
                            return Ok(true);
                        }
                        out.violation = Some(f);
                        abort.store(true, Ordering::Release);
                        return Ok(false);
                    }
                } else if let Some(violation) =
                    check_state_invariants_lazy(eval, ctx, checks, &tr.state, false, || {
                        let mut child_trace = reconstruct_trace(parent_store, sid);
                        child_trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state.clone(),
                        });
                        child_trace
                    })
                {
                    drop(child_trace_guard);
                    if local_exit_suppress() {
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
                drop(child_trace_guard);
            }

            for prop in &checks.action_props {
                match eval_box_action_check(eval, ctx, prop, state, &tr.state) {
                    Ok(true) => {}
                    Ok(false) => {
                        if local_exit_suppress() {
                            return Ok(false);
                        }
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state.clone(),
                        });
                        let v = Violation::ActionProperty {
                            label: prop.display_label.clone(),
                            span: prop.span,
                            in_init: false,
                            trace,
                        };
                        if continue_on_error {
                            out.violations.push(v);
                        } else {
                            out.violation = Some(v);
                            abort.store(true, Ordering::Release);
                            return Ok(false);
                        }
                    }
                    Err(err) => {
                        if local_exit_suppress() {
                            return Ok(false);
                        }
                        let mut trace = reconstruct_trace(parent_store, sid);
                        trace.push(TraceState {
                            action_label: make_label(),
                            state: tr.state,
                        });
                        let code = action_prop_eval_err_code(&err);
                        out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                        abort.store(true, Ordering::Release);
                        return Ok(false);
                    }
                }
            }

            if is_new {
                out.children.push(DiscoveredChild {
                    parent_id: sid,
                    action_label: make_label(),
                    state: tr.state,
                    fp,
                });
            }
            Ok(true)
        });

        if out.violation.is_some() {
            return out;
        }
        if let Some(mut v) = pending_inv_err.take() {
            if !exit_before && eistla_ir::current_thread_tlc_exit_epoch() == initial_gen_exit_epoch
            {
                if let Err(ref err) = next_res
                    && let Violation::EvalFailure { exit_code, .. } = &mut v
                {
                    *exit_code = next_eval_err_code(err);
                }
                out.violation = Some(v);
                abort.store(true, Ordering::Release);
                return out;
            }
            continue;
        }
        if let Err(err) = next_res {
            if !exit_before && eistla_ir::current_thread_tlc_exit_epoch() == initial_gen_exit_epoch
            {
                let trace = reconstruct_trace(parent_store, sid);
                let code = next_eval_err_code(&err);
                out.violation = Some(eval_err_to_violation(&err, code, false, trace));
                abort.store(true, Ordering::Release);
                return out;
            }
            continue;
        }
        if aborted_mid_state {
            out.unpopped.push(sid);
            return out;
        }

        if !any_transition
            && check_deadlock
            && !abort.load(Ordering::Relaxed)
            && !ctx.tlc_exit_requested()
        {
            match is_terminal_state(eval, ctx, resolved.terminal, state) {
                Ok(true) => {}
                Ok(false) => {
                    let trace = reconstruct_trace(parent_store, sid);
                    let v = Violation::Deadlock { trace };
                    let _ = continue_on_error;
                    out.violation = Some(v);
                    abort.store(true, Ordering::Release);
                    return out;
                }
                Err(err) => {
                    let trace = reconstruct_trace(parent_store, sid);
                    out.violation = Some(eval_err_to_violation(&err, 75, false, trace));
                    abort.store(true, Ordering::Release);
                    return out;
                }
            }
        }
    }

    out
}

fn build_state_graph(
    parent_store: &[ParentEntry],
    init_indices: Vec<usize>,
    concrete_init_states: Vec<State>,
    edges: &[(usize, usize, String)],
    raw_edge_targets: &[(usize, usize, State, String)],
    state_limit: usize,
) -> StateGraph {
    let states: Vec<State> = parent_store[..state_limit]
        .iter()
        .map(|e| e.state.clone())
        .collect();
    let mut adj = vec![Vec::new(); states.len()];
    let mut edge_labels: HashMap<(usize, usize, Option<usize>), String> = HashMap::new();
    for (u, v, lbl) in edges {
        if *u < state_limit && *v < state_limit {
            adj[*u].push(*v);
            edge_labels
                .entry((*u, *v, Some(0)))
                .or_insert_with(|| lbl.clone());
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let mut edge_targets: HashMap<(usize, usize), Vec<State>> = HashMap::new();
    for (u, v, target_state, lbl) in raw_edge_targets {
        if *u < state_limit && *v < state_limit {
            let entry = edge_targets.entry((*u, *v)).or_default();
            if !entry.contains(target_state) {
                let t_idx = entry.len();
                entry.push(target_state.clone());
                edge_labels.insert((*u, *v, Some(t_idx)), lbl.clone());
            }
        }
    }
    StateGraph {
        states,
        init_indices,
        concrete_init_states,
        adj,
        edge_targets,
        edge_labels,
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

#[must_use]
pub fn format_action_label(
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

/// Evaluates all `CONSTRAINT` and `TYPE_CONSTRAINT` directives on `state`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluation fails or returns a non-boolean.
pub fn eval_all_state_constraints(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    resolved: &ResolvedSpec,
    state: &State,
) -> EvalResult<bool> {
    if !eval_constraints(eval, ctx, &resolved.constraints, state)? {
        return Ok(false);
    }
    if let Some(tc_op) = resolved.type_constraint {
        let val = eval.eval_op(ctx, tc_op, &state.0, None, false, &[])?;
        match val {
            Value::Bool(true) => {}
            Value::Bool(false) => return Ok(false),
            _ => {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "TYPE_CONSTRAINT must evaluate to BOOLEAN".to_owned(),
                    },
                    eval.spec().op(tc_op).span,
                ));
            }
        }
    }
    Ok(true)
}

/// Evaluates `TERMINAL` on `state`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluation fails or returns a non-boolean.
pub fn is_terminal_state(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    terminal: Option<eistla_ir::OpId>,
    state: &State,
) -> EvalResult<bool> {
    let Some(term_op) = terminal else {
        return Ok(false);
    };
    let val = eval.eval_op(ctx, term_op, &state.0, None, false, &[])?;
    match val {
        Value::Bool(b) => Ok(b),
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: "TERMINAL must evaluate to BOOLEAN".to_owned(),
            },
            eval.spec().op(term_op).span,
        )),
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

/// Evaluates all `ACTION_CONSTRAINT` directives on `(state, next_state)`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluation fails or returns a non-boolean.
pub fn eval_action_constraints(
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

pub(crate) fn check_state_invariants_all(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    in_init: bool,
    trace: &[TraceState],
) -> (Vec<Violation>, Option<Violation>) {
    let inv_err_code = if in_init { 75 } else { 76 };
    let mut violations = Vec::new();
    for (name, inv_op) in &checks.invariants {
        match eval.eval_op(ctx, *inv_op, &state.0, None, false, &[]) {
            Ok(Value::Bool(true)) => {}
            Ok(Value::Bool(false)) => {
                violations.push(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
                if !in_init {
                    return (violations, None);
                }
            }
            Ok(_) => {
                return (
                    violations,
                    Some(Violation::EvalFailure {
                        exit_code: inv_err_code,
                        message: format!("Invariant `{name}` did not evaluate to BOOLEAN"),
                        trace: trace.to_vec(),
                    }),
                );
            }
            Err(err) => {
                return (
                    violations,
                    Some(eval_err_to_violation(
                        &err,
                        inv_err_code,
                        in_init,
                        trace.to_vec(),
                    )),
                );
            }
        }
    }
    for (name, expr, span) in &checks.box_invariants {
        match eval_bool_hir(eval, ctx, expr, state, *span) {
            Ok(true) => {}
            Ok(false) => {
                violations.push(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
                if !in_init {
                    return (violations, None);
                }
            }
            Err(err) => {
                return (
                    violations,
                    Some(eval_err_to_violation(
                        &err,
                        inv_err_code,
                        in_init,
                        trace.to_vec(),
                    )),
                );
            }
        }
    }
    (violations, None)
}

#[must_use]
pub fn action_prop_eval_err_code(err: &EvalError) -> i32 {
    if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
        return 14;
    }
    if matches!(
        &err.kind,
        EvalErrorKind::TypeError { message }
            if message == "Expected BOOLEAN value"
                || message == "Action predicate must evaluate to BOOLEAN"
    ) {
        return 75;
    }
    next_eval_err_code(err)
}

#[must_use]
pub fn next_eval_err_code(err: &EvalError) -> i32 {
    if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
        return 14;
    }
    if err.next_is_spec_eval_err {
        return 75;
    }
    match &err.kind {
        EvalErrorKind::AssertFailed { .. } => 14,
        EvalErrorKind::UnboundVar { .. } | EvalErrorKind::InfiniteSet { .. } => 75,
        EvalErrorKind::TypeError { message }
            if message.starts_with("Attempted to compare ")
                || message.starts_with("Attempted to check equality of ")
                || (message.starts_with("Attempted to check if non-")
                    && message != "Attempted to check if non-sequence is in Seq(...)")
                || message == "Attempted to check if a non-number value is an element of Real."
                || message == "Attempted to check if a non-real value is an element of Real."
                || message.starts_with("Attempted to check if the non-enumerable value")
                || message == "EXCEPT applied to non-function value"
                || message == "Attempted to apply tuple to a non-integer argument."
                || message == "Attempted to apply record to a non-string argument."
                || message
                    == "Attempted to apply EXCEPT with string key to non-lambda function over sequence keys."
                || message == "DOMAIN applied to non-function value"
                || message == "Right-hand side of \\in must be a set"
                || message == "Expected a set value"
                || message == "Cannot enumerate non-set value"
                || message == "Arithmetic operator requires integer operands"
                || message == "Arithmetic operation requires numeric operand"
                || message == "Arithmetic operation requires numeric operands"
                || message == "Unary '-' requires integer or real operand"
                || message == "Unary '-' requires numeric operand"
                || message == "Exponentiation requires an integer exponent"
                || message == "Real operands are only valid with +, -, *, /, ^"
                || message == "Range `..` requires integer bounds"
                || message.starts_with("Tuple binder ")
                || message == "Tuple pattern length mismatch"
                || message
                    == "Argument mismatch in operator application (empty tuple binder <<>>)" =>
        {
            75
        }
        EvalErrorKind::EvalFailure { message }
            if message.contains("recursion depth exceeded")
                || message.contains("CHOOSE found no element")
                || message == "Attempted to evaluate unbounded CHOOSE or quantifier"
                || message == "CASE expression had no matching arm and no OTHER"
                || message == "RandomElement applied to empty set"
                || message == "Cannot select random element from empty set"
                || message == "RandomSubset requires k >= 0"
                || message == "Indeterminate operation with Infinity"
                || message == "Indeterminate Infinity * 0"
                || message == "Indeterminate 0 * Infinity"
                || message == "Unsupported operation with Infinity" =>
        {
            75
        }
        _ => 255,
    }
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

#[must_use]
pub fn constraint_err_code(err: &EvalError) -> i32 {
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

#[must_use]
pub fn is_inv_type_err_violation(v: &Violation) -> bool {
    matches!(
        v,
        Violation::EvalFailure {
            exit_code: 76,
            message,
            ..
        } if message.starts_with("Attempted to compare ")
            || message.starts_with("Attempted to check ")
    )
}

#[must_use]
pub fn eval_err_to_violation(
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
        EvalErrorKind::UnsupportedTemporal { .. } | EvalErrorKind::UnderspecifiedInit { .. } => {
            Violation::EvalFailure {
                exit_code: 255,
                message: err.message(),
                trace: Vec::new(),
            }
        }
        _ if err.liveness_is_runtime_err => Violation::EvalFailure {
            exit_code: 255,
            message: err.message(),
            trace,
        },
        EvalErrorKind::TypeError { message }
            if default_code == 77
                && (message.starts_with("Attempted to compare ")
                    || message.starts_with("Attempted to check equality of ")) =>
        {
            Violation::EvalFailure {
                exit_code: 75,
                message: err.message(),
                trace,
            }
        }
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
