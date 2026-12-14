//! Multi-node TCP loopback integration tests on real `examples/*.tla` + `examples/*.cfg` models.
//!
//! Proves that `eistla_cluster` (1, 3, and 4 nodes on ephemeral loopback sockets)
//! matches single-node `eistla_runtime::run_bfs` in `distinct_states`, detected
//! violation/deadlock, and trace validity on real `Consensus` and `StorageMini` models.

use std::cell::RefCell;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use eistla_cluster::{ClusterRunOptions, owner_for_fp, run_cluster_with_listener};
use eistla_ir::{
    AssumeDef, BinOp, CfgFile, CheckOutcome, ClusterConfig, CompiledSpec, EvalContext, EvalResult,
    HirExpr, ModuleId, OpBody, OpDef, OpId, OpLevel, RunConfig, RunMode, Span, SpecEvaluator,
    State, TraceState, Transition, Value, VarDecl, VarId, Violation,
};
use eistla_runtime::cli::run_checker;
use eistla_runtime::eval::resolve_spec_directives;
use eistla_runtime::{HirEvaluator, RuntimeContext, run_bfs};
use eistla_sema::load_module_graph;
use eistla_syntax::parse_cfg;

fn find_examples_dir() -> PathBuf {
    let mut candidates = Vec::new();
    if let Ok(srcdir) = std::env::var("TEST_SRCDIR") {
        let base = PathBuf::from(srcdir);
        if let Ok(ws) = std::env::var("TEST_WORKSPACE") {
            candidates.push(base.join(ws).join("examples"));
        }
        candidates.push(base.join("_main/examples"));
        candidates.push(base.join("eistla+/examples"));
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                candidates.push(entry.path().join("examples"));
            }
        }
        candidates.push(base.join("examples"));
    }
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let p = PathBuf::from(manifest_dir);
        if let Some(root) = p.ancestors().nth(2) {
            candidates.push(root.join("examples"));
        }
    }
    candidates.push(PathBuf::from("examples"));

    for dir in &candidates {
        if dir.join("MCConsensus.tla").is_file() && dir.join("MCStorageMini.tla").is_file() {
            return dir.clone();
        }
    }
    panic!("could not locate examples/ testdata directory; checked: {candidates:?}");
}

#[derive(Clone)]
struct LoadedModel {
    specs_dir: PathBuf,
    root_module: String,
    config_path: PathBuf,
    spec: Arc<CompiledSpec>,
    cfg: CfgFile,
}

fn load_model(root_module: &str, cfg_name: &str) -> LoadedModel {
    let specs_dir = find_examples_dir();
    let config_path = specs_dir.join(cfg_name);
    let cfg_text = std::fs::read_to_string(&config_path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", config_path.display()));
    let cfg = parse_cfg(&cfg_text)
        .unwrap_or_else(|e| panic!("failed parsing {}: {e}", config_path.display()));
    let spec = Arc::new(
        load_module_graph(&specs_dir, root_module, &[])
            .unwrap_or_else(|e| panic!("failed loading {root_module}: {e}")),
    );
    LoadedModel {
        specs_dir,
        root_module: root_module.to_owned(),
        config_path,
        spec,
        cfg,
    }
}

fn make_eval_ctx(model: &LoadedModel) -> (HirEvaluator, RuntimeContext) {
    let eval = HirEvaluator::new(Arc::clone(&model.spec));
    let ctx = RuntimeContext::new(Arc::clone(&model.spec), model.cfg.clone(), [], 1)
        .unwrap_or_else(|e| panic!("RuntimeContext::new failed for {}: {e}", model.root_module));
    (eval, ctx)
}

fn bind_ephemeral_listeners(n: usize) -> (Vec<TcpListener>, Vec<String>) {
    let mut listeners = Vec::with_capacity(n);
    let mut addrs = Vec::with_capacity(n);
    for _ in 0..n {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback socket");
        let addr = listener
            .local_addr()
            .expect("listener local_addr")
            .to_string();
        listeners.push(listener);
        addrs.push(addr);
    }
    (listeners, addrs)
}

fn run_single_node_reference(model: &LoadedModel, check_deadlock: bool) -> CheckOutcome {
    let (eval, ctx) = make_eval_ctx(model);
    let cfg = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        seed: 1,
        fp_index: 0,
        check_deadlock,
        tool_mode: false,
        lncheck: String::new(),
        cluster: None,
        work_dir: model.specs_dir.clone(),
        config_path: model.config_path.clone(),
        root_module: model.root_module.clone(),
        ..RunConfig::default()
    };
    run_bfs(&eval, &ctx, &cfg)
}

fn run_real_cluster(
    model: &LoadedModel,
    nodes: usize,
    workers_per_node: usize,
    batch_size: usize,
    check_deadlock: bool,
) -> Vec<CheckOutcome> {
    run_real_cluster_with_options(
        model,
        nodes,
        workers_per_node,
        batch_size,
        check_deadlock,
        ClusterRunOptions::default(),
    )
}

fn run_real_cluster_with_options(
    model: &LoadedModel,
    nodes: usize,
    workers_per_node: usize,
    batch_size: usize,
    check_deadlock: bool,
    opts: ClusterRunOptions,
) -> Vec<CheckOutcome> {
    let (listeners, addrs) = bind_ephemeral_listeners(nodes);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(nodes);
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let cfg = RunConfig {
                mode: RunMode::Check,
                workers: workers_per_node,
                seed: 1,
                fp_index: 0,
                check_deadlock,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs.clone(),
                    node_id,
                    batch_size,
                }),
                work_dir: model.specs_dir.clone(),
                config_path: model.config_path.clone(),
                root_module: model.root_module.clone(),
                ..RunConfig::default()
            };
            handles.push(
                std::thread::Builder::new()
                    .name(format!("cluster-node-{node_id}"))
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let (eval, ctx) = make_eval_ctx(model);
                        run_cluster_with_listener(&eval, &ctx, &cfg, listener, opts)
                    })
                    .expect("spawn cluster node thread"),
            );
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    })
}

fn resolve_init_next_ops(eval: &HirEvaluator, ctx: &RuntimeContext) -> (OpId, OpId) {
    let resolved = resolve_spec_directives(eval.spec(), ctx.cfg(), &|op| ctx.resolve_op(op))
        .expect("resolve spec directives");
    (
        resolved.init_op.expect("resolved INIT operator"),
        resolved.next_op.expect("resolved NEXT operator"),
    )
}

fn find_invariant_op(spec: &CompiledSpec, ctx: &RuntimeContext, inv_name: &str) -> OpId {
    let raw = spec
        .ops
        .iter()
        .find(|op| op.name == inv_name)
        .unwrap_or_else(|| panic!("missing invariant `{inv_name}`"))
        .id;
    ctx.resolve_op(raw)
}

fn replay_trace_on_spec(eval: &HirEvaluator, ctx: &RuntimeContext, trace: &[TraceState]) {
    assert!(!trace.is_empty(), "counterexample trace must not be empty");
    let (init_op, next_op) = resolve_init_next_ops(eval, ctx);
    let init_states = eval.generate_init(ctx, init_op).expect("generate_init");
    assert!(
        init_states.contains(&trace[0].state),
        "trace initial state is not in Init"
    );
    for (step_idx, pair) in trace.windows(2).enumerate() {
        let succs = eval
            .generate_next(ctx, next_op, &pair[0].state)
            .expect("generate_next during trace replay");
        assert!(
            succs.iter().any(|t| t.state == pair[1].state),
            "trace step {} (`{}`) is not a valid Next transition",
            step_idx + 1,
            pair[1].action_label
        );
    }
}

fn assert_invariant_cluster_outcome(
    outcomes: &[CheckOutcome],
    model: &LoadedModel,
    expected_inv: &str,
) {
    let (eval, ctx) = make_eval_ctx(model);
    let inv_op = find_invariant_op(eval.spec(), &ctx, expected_inv);
    for outcome in outcomes {
        let CheckOutcome::Violated(
            Violation::Invariant {
                name,
                in_init,
                trace,
            },
            _,
        ) = outcome
        else {
            panic!("expected Violation::Invariant({expected_inv}), got {outcome:?}");
        };
        assert_eq!(name, expected_inv);
        assert!(!in_init);
        replay_trace_on_spec(&eval, &ctx, trace);
        let last_state = &trace.last().expect("non-empty trace").state;
        let inv_val = eval
            .eval_op(&ctx, inv_op, &last_state.0, None, false, &[])
            .expect("evaluate violated invariant on final state");
        assert_eq!(
            inv_val,
            Value::Bool(false),
            "final trace state must falsify invariant `{expected_inv}`"
        );
    }
}

fn assert_same_success_counts(outcomes: &[CheckOutcome], expected_distinct: u64) {
    for outcome in outcomes {
        match outcome {
            CheckOutcome::Success(stats) => {
                assert_eq!(stats.distinct_states, expected_distinct);
            }
            other => panic!("expected CheckOutcome::Success, got {other:?}"),
        }
    }
}

#[test]
fn real_spec_consensus_symmetry_passing_matches_across_1_3_4_nodes() {
    let model = load_model("MCConsensus", "consensus_ok.cfg");
    let single = run_single_node_reference(&model, true);
    let CheckOutcome::Success(single_stats) = single else {
        panic!("expected single-node Success for consensus_ok, got {single:?}");
    };
    assert!(
        single_stats.distinct_states >= 50,
        "expected substantial state space, got {}",
        single_stats.distinct_states
    );

    let res_1 = run_real_cluster(&model, 1, 2, 16, true);
    let res_3 = run_real_cluster(&model, 3, 2, 16, true);
    let res_4 = run_real_cluster(&model, 4, 2, 16, true);
    assert_same_success_counts(&res_1, single_stats.distinct_states);
    assert_same_success_counts(&res_3, single_stats.distinct_states);
    assert_same_success_counts(&res_4, single_stats.distinct_states);
}

#[test]
fn real_spec_storage_passing_matches_across_1_and_3_nodes() {
    let model = load_model("MCStorageMini", "storage_ok.cfg");
    let single = run_single_node_reference(&model, true);
    let CheckOutcome::Success(single_stats) = single else {
        panic!("expected single-node Success for storage_ok, got {single:?}");
    };
    assert!(
        single_stats.distinct_states >= 20,
        "expected substantial state space, got {}",
        single_stats.distinct_states
    );

    let res_1 = run_real_cluster(&model, 1, 2, 32, true);
    let res_3 = run_real_cluster(&model, 3, 2, 32, true);
    assert_same_success_counts(&res_1, single_stats.distinct_states);
    assert_same_success_counts(&res_3, single_stats.distinct_states);
}

#[test]
fn real_spec_fault_invariant_and_witness_reconstruct_valid_traces() {
    let fault_model = load_model("MCConsensus", "consensus_fault.cfg");
    let single_fault = run_single_node_reference(&fault_model, false);
    assert_invariant_cluster_outcome(&[single_fault], &fault_model, "SingleLeaderPerTerm");
    let fault_1 = run_real_cluster(&fault_model, 1, 2, 8, false);
    let fault_3 = run_real_cluster(&fault_model, 3, 2, 8, false);
    let fault_4 = run_real_cluster(&fault_model, 4, 2, 8, false);
    assert_invariant_cluster_outcome(&fault_1, &fault_model, "SingleLeaderPerTerm");
    assert_invariant_cluster_outcome(&fault_3, &fault_model, "SingleLeaderPerTerm");
    assert_invariant_cluster_outcome(&fault_4, &fault_model, "SingleLeaderPerTerm");

    let witness_model = load_model("MCConsensus", "consensus_witness.cfg");
    let single_witness = run_single_node_reference(&witness_model, false);
    assert_invariant_cluster_outcome(&[single_witness], &witness_model, "WitnessCommitted");
    let witness_3 = run_real_cluster(&witness_model, 3, 2, 8, false);
    assert_invariant_cluster_outcome(&witness_3, &witness_model, "WitnessCommitted");
}

#[test]
fn real_spec_deadlock_detected_and_replayed_across_1_and_3_nodes() {
    let deadlock_model = load_model("MCConsensus", "consensus_deadlock.cfg");
    let (eval, ctx) = make_eval_ctx(&deadlock_model);
    let (_, next_op) = resolve_init_next_ops(&eval, &ctx);

    let assert_deadlock = |outcomes: &[CheckOutcome]| {
        for outcome in outcomes {
            let CheckOutcome::Violated(Violation::Deadlock { trace }, _) = outcome else {
                panic!("expected Violation::Deadlock, got {outcome:?}");
            };
            replay_trace_on_spec(&eval, &ctx, trace);
            let last_state = &trace.last().expect("non-empty deadlock trace").state;
            let succs = eval
                .generate_next(&ctx, next_op, last_state)
                .expect("generate_next on deadlock state");
            assert!(
                succs.is_empty(),
                "deadlock state must have 0 Next successors, found {}",
                succs.len()
            );
        }
    };

    let single = run_single_node_reference(&deadlock_model, true);
    assert_deadlock(&[single]);
    let res_1 = run_real_cluster(&deadlock_model, 1, 2, 8, true);
    let res_3 = run_real_cluster(&deadlock_model, 3, 2, 8, true);
    assert_deadlock(&res_1);
    assert_deadlock(&res_3);
}

struct CountingAssumeEvaluator {
    inner: HirEvaluator,
    assume_evals: AtomicUsize,
}

impl SpecEvaluator for CountingAssumeEvaluator {
    fn spec(&self) -> &CompiledSpec {
        self.inner.spec()
    }

    fn eval_op(
        &self,
        ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        args: &[Value],
    ) -> EvalResult<Value> {
        self.inner
            .eval_op(ctx, op, state, next_state, in_prime, args)
    }

    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value> {
        self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
    }

    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
        self.assume_evals.fetch_add(1, Ordering::SeqCst);
        self.inner.eval_assume(ctx, idx)
    }

    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
        self.inner.generate_init(ctx, init_op)
    }

    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        self.inner.generate_init_expr(ctx, expr)
    }

    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        self.inner.generate_next(ctx, next_op, state)
    }

    fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        self.inner.generate_next_expr(ctx, expr, state)
    }

    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool> {
        self.inner.check_enabled(ctx, expr, state)
    }

    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool> {
        self.inner.eval_action_bool(ctx, expr, state, next_state)
    }
}

fn make_assume_once_spec() -> Arc<CompiledSpec> {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: Span::default(),
    };
    Arc::new(CompiledSpec {
        root_module: "AssumeOnce".to_owned(),
        module_names: vec!["AssumeOnce".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: Span::default(),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: Span::default(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: Span::default(),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: Span::default(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), Span::default())),
                    rhs: Box::new(vx()),
                    span: Span::default(),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: vec![AssumeDef {
            name: Some("PositiveAssume".to_owned()),
            expr: HirExpr::Bool(true),
            span: Span::default(),
        }],
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    })
}

#[test]
fn run_checker_with_cluster_evaluates_assumptions_once() {
    thread_local! {
        static TEST_LISTENER: RefCell<Option<TcpListener>> = const { RefCell::new(None) };
    }

    fn test_cluster_hook(
        eval: &dyn SpecEvaluator,
        ctx: &dyn EvalContext,
        cfg: &RunConfig,
    ) -> CheckOutcome {
        let listener = TEST_LISTENER
            .with(|slot| slot.borrow_mut().take())
            .expect("listener must be populated before run_checker");
        run_cluster_with_listener(eval, ctx, cfg, listener, ClusterRunOptions::default())
    }

    let spec = make_assume_once_spec();
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let (listeners, addrs) = bind_ephemeral_listeners(1);
    TEST_LISTENER.with(|slot| *slot.borrow_mut() = Some(listeners.into_iter().next().unwrap()));

    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("RuntimeContext");
    let eval = CountingAssumeEvaluator {
        inner: HirEvaluator::new(spec),
        assume_evals: AtomicUsize::new(0),
    };
    let run_cfg = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        seed: 1,
        fp_index: 0,
        check_deadlock: true,
        tool_mode: false,
        lncheck: String::new(),
        cluster: Some(ClusterConfig {
            nodes: addrs,
            node_id: 0,
            batch_size: 4,
        }),
        work_dir: PathBuf::new(),
        config_path: PathBuf::new(),
        root_module: "AssumeOnce".to_owned(),
        ..RunConfig::default()
    };
    let outcome = run_checker(&eval, &ctx, &run_cfg, Some(test_cluster_hook));
    match outcome {
        CheckOutcome::Success(stats) => assert_eq!(stats.distinct_states, 1),
        other => panic!("expected Success for cluster assume test, got {other:?}"),
    }
    assert_eq!(
        eval.assume_evals.load(Ordering::SeqCst),
        1,
        "cluster mode must evaluate ASSUMEs once (not twice)"
    );
}

#[test]
fn round13_cluster_constant_inv_and_prop_false_return_config_error_before_assumes() {
    let mut spec = make_assume_once_spec();
    let s = Arc::make_mut(&mut spec);
    let const_false_id = eistla_ir::OpId(u16::try_from(s.ops.len()).unwrap());
    s.ops.push(eistla_ir::OpDef {
        id: const_false_id,
        name: "ConstFalse".to_owned(),
        module: eistla_ir::ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level: eistla_ir::OpLevel::Constant,
        span: eistla_ir::Span::default(),
        body: eistla_ir::OpBody::Expr(eistla_ir::HirExpr::Bool(false)),
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
    });
    for (invs, props, want_sub) in [
        (
            vec!["ConstFalse".to_owned()],
            vec![],
            "The invariant of ConstFalse is equal to FALSE",
        ),
        (
            vec![],
            vec!["ConstFalse".to_owned()],
            "The property of ConstFalse is equal to FALSE",
        ),
    ] {
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: invs,
            properties: props,
            ..CfgFile::default()
        };
        let (listeners, addrs) = bind_ephemeral_listeners(1);
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        let eval = CountingAssumeEvaluator {
            inner: HirEvaluator::new(Arc::clone(&spec)),
            assume_evals: AtomicUsize::new(0),
        };
        let run_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 0,
            check_deadlock: true,
            tool_mode: false,
            lncheck: String::new(),
            cluster: Some(ClusterConfig {
                nodes: addrs,
                node_id: 0,
                batch_size: 4,
            }),
            work_dir: PathBuf::new(),
            config_path: PathBuf::new(),
            root_module: "AssumeOnce".to_owned(),
            ..RunConfig::default()
        };
        let out = run_cluster_with_listener(
            &eval,
            &ctx,
            &run_cfg,
            listeners.into_iter().next().unwrap(),
            ClusterRunOptions::default(),
        );
        assert!(
            matches!(&out, CheckOutcome::ConfigError(m) if m.contains(want_sub)),
            "expected ConfigError containing `{want_sub}`, got {out:?}"
        );
        assert_eq!(eval.assume_evals.load(Ordering::SeqCst), 0);
    }
}

#[allow(clippy::too_many_lines)]
fn build_r14_cluster_spec() -> Arc<CompiledSpec> {
    let sp = Span::default();
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp,
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp);
    let init_eq_0 = || HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(vx()),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp,
    };
    let box_stutter = |act: HirExpr| HirExpr::BoxAction {
        action: Box::new(act),
        vars: Box::new(vx()),
        span: sp,
    };
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp,
    };
    let mk_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level,
        span: sp,
        body: OpBody::Expr(body),
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
    };
    let add_1_mod_4 = HirExpr::BinOp {
        op: BinOp::Mod,
        lhs: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp,
        }),
        rhs: Box::new(HirExpr::Int(4)),
        span: sp,
    };
    let stutter = eq(vxp(), vx());
    let ops = vec![
        mk_op(0, "Init", OpLevel::State, init_eq_0()),
        mk_op(1, "Next", OpLevel::Action, stutter.clone()),
        mk_op(2, "ConstFalse", OpLevel::Constant, HirExpr::Bool(false)),
        mk_op(
            3,
            "SpecConstInit",
            OpLevel::Temporal,
            HirExpr::And(vec![HirExpr::Bool(false), box_stutter(stutter.clone())], sp),
        ),
        mk_op(
            4,
            "SpecFalseNext",
            OpLevel::Temporal,
            HirExpr::And(vec![init_eq_0(), box_stutter(HirExpr::Bool(false))], sp),
        ),
        mk_op(
            5,
            "SpecInline",
            OpLevel::Temporal,
            HirExpr::And(vec![init_eq_0(), box_stutter(eq(vxp(), add_1_mod_4))], sp),
        ),
        mk_op(
            6,
            "SpecConstEq",
            OpLevel::Temporal,
            HirExpr::And(
                vec![
                    eq(HirExpr::Int(1), HirExpr::Int(1)),
                    box_stutter(stutter.clone()),
                ],
                sp,
            ),
        ),
        mk_op(
            7,
            "HelperConstFalse",
            OpLevel::Constant,
            eq(HirExpr::Int(1), HirExpr::Int(2)),
        ),
        mk_op(
            8,
            "SpecWithHelperConstFalse",
            OpLevel::Temporal,
            HirExpr::And(
                vec![
                    init_eq_0(),
                    box_stutter(stutter),
                    HirExpr::OpCall {
                        op: OpId(7),
                        args: Vec::new(),
                        span: sp,
                    },
                ],
                sp,
            ),
        ),
    ];
    Arc::new(CompiledSpec {
        root_module: "R14Cluster".to_owned(),
        module_names: vec!["R14Cluster".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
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
    })
}

#[test]
fn round14_cluster_const_init_next_rejected_and_inline_spec_supported() {
    let spec = build_r14_cluster_spec();
    for (cfg, want_sub) in [
        (
            CfgFile {
                init: Some("ConstFalse".to_owned()),
                next: Some("Next".to_owned()),
                ..CfgFile::default()
            },
            "The initial predicate ConstFalse cannot be a constant",
        ),
        (
            CfgFile {
                init: Some("Init".to_owned()),
                next: Some("ConstFalse".to_owned()),
                ..CfgFile::default()
            },
            "The next-state relation ConstFalse cannot be a constant",
        ),
        (
            CfgFile {
                specification: Some("SpecConstInit".to_owned()),
                ..CfgFile::default()
            },
            "The spec is trivially false because FALSE is false.",
        ),
        (
            CfgFile {
                specification: Some("SpecConstEq".to_owned()),
                ..CfgFile::default()
            },
            "The initial predicate cannot be a constant",
        ),
        (
            CfgFile {
                specification: Some("SpecWithHelperConstFalse".to_owned()),
                ..CfgFile::default()
            },
            "The spec is trivially false because HelperConstFalse is false.",
        ),
    ] {
        let model = LoadedModel {
            specs_dir: PathBuf::new(),
            root_module: "R14Cluster".to_owned(),
            config_path: PathBuf::new(),
            spec: Arc::clone(&spec),
            cfg,
        };
        let res = run_real_cluster(&model, 1, 1, 4, true);
        assert!(
            matches!(&res[0], CheckOutcome::ConfigError(m) if m.contains(want_sub)),
            "expected ConfigError `{want_sub}`, got {res:?}"
        );
    }
    let ok_false_model = LoadedModel {
        specs_dir: PathBuf::new(),
        root_module: "R14Cluster".to_owned(),
        config_path: PathBuf::new(),
        spec: Arc::clone(&spec),
        cfg: CfgFile {
            specification: Some("SpecFalseNext".to_owned()),
            ..CfgFile::default()
        },
    };
    let ok_false_1 = run_real_cluster(&ok_false_model, 1, 1, 4, false);
    assert!(matches!(
        ok_false_1[0],
        CheckOutcome::Success(ref st) if st.distinct_states == 1
    ));

    let inline_model = LoadedModel {
        specs_dir: PathBuf::new(),
        root_module: "R14Cluster".to_owned(),
        config_path: PathBuf::new(),
        spec,
        cfg: CfgFile {
            specification: Some("SpecInline".to_owned()),
            ..CfgFile::default()
        },
    };
    for nodes in [1usize, 3usize] {
        let outs = run_real_cluster(&inline_model, nodes, 2, 2, true);
        assert!(outs.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(st) if st.distinct_states == 4
        )));
    }
}

#[test]
fn round15_cluster_split_init_spec_and_symmetry_trace_validity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_r15_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _cleanup = Cleanup(dir.clone());
    let src = "\
---- MODULE R15Cluster ----
EXTENDS Integers, TLC
VARIABLE x, y
Init0 == x \\in {0, 1}
InitA == x \\in {0, 1}
InitB == y \\in {2, 3}
Next ==
    \\/ x' = x /\\ y' = y
SpecPartial == Init0 /\\ (y = 2) /\\ [][Next]_<<x, y>>
SpecTwoOps == InitA /\\ InitB /\\ [][Next]_<<x, y>>
====
";
    std::fs::write(dir.join("R15Cluster.tla"), src).unwrap();
    let spec = Arc::new(load_module_graph(&dir, "R15Cluster", &[]).expect("compile R15Cluster"));

    for (spec_name, want_distinct) in [("SpecPartial", 2u64), ("SpecTwoOps", 4u64)] {
        let model = LoadedModel {
            specs_dir: PathBuf::new(),
            root_module: "R15Cluster".to_owned(),
            config_path: PathBuf::new(),
            spec: Arc::clone(&spec),
            cfg: CfgFile {
                specification: Some(spec_name.to_owned()),
                ..CfgFile::default()
            },
        };
        for nodes in [1usize, 3usize] {
            let outs = run_real_cluster(&model, nodes, 2, 2, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Success(st) if st.distinct_states == want_distinct
                )),
                "{spec_name} on {nodes} nodes expected {want_distinct} distinct states, got {outs:?}"
            );
        }
    }

    let sym_src = "\
---- MODULE R15SymTrace ----
EXTENDS Integers, TLC
CONSTANT N1, N2
VARIABLES a, b, step
Sym == Permutations({N1, N2})
Init == a = N1 /\\ b = N2 /\\ step = 0
Next ==
    \\/ (step = 0 /\\ a' = N2 /\\ b' = N1 /\\ step' = 1)
    \\/ (step = 1 /\\ a' = N1 /\\ b' = N2 /\\ step' = 2)
    \\/ (step = 2 /\\ a' = a /\\ b' = b /\\ step' = 2)
Inv == step < 2
====
";
    std::fs::write(dir.join("R15SymTrace.tla"), sym_src).unwrap();
    let sym_spec =
        Arc::new(load_module_graph(&dir, "R15SymTrace", &[]).expect("compile R15SymTrace"));
    let sym_cfg_txt = "\
CONSTANT N1 = N1 N2 = N2
INIT Init
NEXT Next
SYMMETRY Sym
INVARIANT Inv
";
    let sym_model = LoadedModel {
        specs_dir: PathBuf::new(),
        root_module: "R15SymTrace".to_owned(),
        config_path: PathBuf::new(),
        spec: sym_spec,
        cfg: parse_cfg(sym_cfg_txt).expect("parse sym cfg"),
    };
    let sym_outs = run_real_cluster(&sym_model, 3, 2, 2, false);
    assert_invariant_cluster_outcome(&sym_outs, &sym_model, "Inv");

    let _ = std::fs::remove_dir_all(&dir);
}

fn run_single_node_cluster_case(dir: &std::path::Path, mod_name: &str, src: &str) -> CheckOutcome {
    std::fs::write(dir.join(format!("{mod_name}.tla")), src).unwrap();
    let spec = Arc::new(load_module_graph(dir, mod_name, &[]).expect("compile"));
    let model = LoadedModel {
        specs_dir: PathBuf::new(),
        root_module: mod_name.to_owned(),
        config_path: PathBuf::new(),
        spec,
        cfg: CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            ..CfgFile::default()
        },
    };
    let mut outs = run_real_cluster(&model, 1, 1, 4, false);
    outs.remove(0)
}

#[test]
fn round18_cluster_preserves_unencodable_state_in_local_trace() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_r18_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _cleanup = Cleanup(dir.clone());

    // Case 1a: Init = Nat, Inv evaluates Nat = 0 -> EvalFailure(75) with State 1 preserved.
    let c1a = run_single_node_cluster_case(
        &dir,
        "R18UnencodableInitErr",
        "\
---- MODULE R18UnencodableInitErr ----
EXTENDS Naturals
VARIABLE x
Init == x = Nat
Next == x' = x
Inv == x = 0
====
",
    );
    assert!(
        matches!(
            &c1a,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, trace, .. }, _)
                if trace.len() == 1 && matches!(trace[0].state.0[0], eistla_ir::Value::LazySet(_))
        ),
        "expected Violated(EvalFailure(75)) with initial Nat state, got {c1a:?}"
    );

    // Case 1b: Init = Nat, Inv == 0 \notin x -> Invariant violation with State 1 preserved.
    let c1b = run_single_node_cluster_case(
        &dir,
        "R18UnencodableInitInv",
        "\
---- MODULE R18UnencodableInitInv ----
EXTENDS Naturals
VARIABLE x
Init == x = Nat
Next == x' = x
Inv == 0 \\notin x
====
",
    );
    assert!(
        matches!(
            &c1b,
            CheckOutcome::Violated(
                Violation::Invariant { name, in_init: true, trace },
                _
            ) if name == "Inv"
                && trace.len() == 1
                && matches!(trace[0].state.0[0], eistla_ir::Value::LazySet(_))
        ),
        "expected Violated(Invariant) with initial Nat state, got {c1b:?}"
    );

    // Case 2: Next transitions 0 -> Nat, Inv == x = 0 -> EvalFailure(75) with both states preserved.
    let c2 = run_single_node_cluster_case(
        &dir,
        "R18UnencodableNextErr",
        "\
---- MODULE R18UnencodableNextErr ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = Nat
Inv == x = 0
====
",
    );
    assert!(
        matches!(
            &c2,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, trace, .. }, _)
                if trace.len() == 2
                    && trace[0].state.0[0] == eistla_ir::Value::Int(0)
                    && matches!(trace[1].state.0[0], eistla_ir::Value::LazySet(_))
        ),
        "expected Violated(EvalFailure(75)) with [0, Nat] trace, got {c2:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_1_cluster_negative_ints_qualified_and_builtin_overrides_and_type_rejection() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m1_1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _cleanup = Cleanup(dir.clone());

    std::fs::write(
        dir.join("ClusSub.tla"),
        "\
---- MODULE ClusSub ----
SubVal == 10
Common == 100
====
",
    )
    .unwrap();
    std::fs::write(
        dir.join("ClusMain.tla"),
        "\
---- MODULE ClusMain ----
EXTENDS Integers
CONSTANT N
VARIABLE x
M == INSTANCE ClusSub
Common == 1
MyPlus(a, b) == (a - (0 - b)) - (0 - 1)
MySubVal == 20
MyCommon == 200
Init == x = N
Next == x' = IF x < 0 THEN (x + 1) ELSE x
Inv == M!SubVal = 20 /\\ Common = 1 /\\ M!Common = 200 /\\ x <= 1
====
",
    )
    .unwrap();
    std::fs::write(
        dir.join("ClusMain.cfg"),
        "\
INIT Init
NEXT Next
INVARIANT Inv
CONSTANTS
    N = -4
    + <- MyPlus
    M!SubVal <- MySubVal
    Common <- [ClusSub] MyCommon
",
    )
    .unwrap();

    let cfg_text = std::fs::read_to_string(dir.join("ClusMain.cfg")).unwrap();
    let cfg = parse_cfg(&cfg_text).expect("parse ClusMain.cfg");
    let spec = Arc::new(load_module_graph(&dir, "ClusMain", &[]).expect("load ClusMain"));
    let model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ClusMain".to_owned(),
        config_path: dir.join("ClusMain.cfg"),
        spec,
        cfg,
    };
    let single = run_single_node_reference(&model, false);
    assert!(
        matches!(single, CheckOutcome::Success(ref s) if s.distinct_states == 3),
        "single-node expected 3 distinct states (-4 -> -2 -> 0), got {single:?}"
    );
    let cluster_outcomes = run_real_cluster(&model, 3, 1, 2, false);
    assert_same_success_counts(&cluster_outcomes, 3);

    // Support TYPE / TYPE_CONSTRAINT / TERMINAL in build_cluster_plan, rejecting undefined targets.
    for ok_directive in [
        "INIT Init\nNEXT Next\nINVARIANT Inv\nTYPE Inv\nCONSTANTS\n    N = -4\n    + <- MyPlus\n    M!SubVal <- MySubVal\n    Common <- [ClusSub] MyCommon\n",
        "INIT Init\nNEXT Next\nINVARIANT Inv\nTYPE_CONSTRAINT Inv\nCONSTANTS\n    N = -4\n    + <- MyPlus\n    M!SubVal <- MySubVal\n    Common <- [ClusSub] MyCommon\n",
        "INIT Init\nNEXT Next\nINVARIANT Inv\nTERMINAL Inv\nCONSTANTS\n    N = -4\n    + <- MyPlus\n    M!SubVal <- MySubVal\n    Common <- [ClusSub] MyCommon\n",
    ] {
        let ok_cfg = parse_cfg(ok_directive).expect("parse directive cfg");
        let ok_model = LoadedModel {
            cfg: ok_cfg,
            ..model.clone()
        };
        let ok_outcomes = run_real_cluster(&ok_model, 1, 1, 2, false);
        assert_same_success_counts(&ok_outcomes, 3);
    }
    for bad_directive in [
        "INIT Init\nNEXT Next\nTYPE MissingOp\nCONSTANT N = -4\n",
        "INIT Init\nNEXT Next\nTYPE_CONSTRAINT MissingOp\nCONSTANT N = -4\n",
        "INIT Init\nNEXT Next\nTERMINAL MissingOp\nCONSTANT N = -4\n",
    ] {
        let bad_cfg = parse_cfg(bad_directive).expect("parse directive cfg");
        let bad_model = LoadedModel {
            cfg: bad_cfg,
            ..model.clone()
        };
        let bad_outcomes = run_real_cluster(&bad_model, 1, 1, 2, false);
        assert!(
            matches!(&bad_outcomes[0], CheckOutcome::ConfigError(msg)
                if msg.contains("TYPE") || msg.contains("TERMINAL")),
            "expected ConfigError for {bad_directive}, got {:?}",
            bad_outcomes[0]
        );
    }
}

#[test]
fn m1_3_cluster_zero_var_assume_only_and_constant_invariants() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m1_3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _cleanup = Cleanup(dir.clone());

    std::fs::write(
        dir.join("M13ZeroCluster.tla"),
        "\
---- MODULE M13ZeroCluster ----
EXTENDS Naturals
Faded == CHOOSE c : c \\notin {1, 2}
ASSUME 2 + 2 = 4 /\\ Faded # 1
OkInv == 1 < 2
BadInv == 1 > 2
====
",
    )
    .unwrap();
    let spec =
        Arc::new(load_module_graph(&dir, "M13ZeroCluster", &[]).expect("compile M13ZeroCluster"));

    let ok_cfg = parse_cfg("CONSTANT Faded = Faded\nINVARIANT OkInv\n").unwrap();
    let ok_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M13ZeroCluster".to_owned(),
        config_path: dir.join("ok.cfg"),
        spec: Arc::clone(&spec),
        cfg: ok_cfg,
    };
    let ok_outs = run_real_cluster(&ok_model, 2, 1, 2, false);
    assert!(
        ok_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(st) if st.distinct_states == 0)),
        "expected 0-var ASSUME-only spec to succeed with 0 states on cluster, got {ok_outs:?}"
    );

    let bad_cfg = parse_cfg("CONSTANT Faded = Faded\nINVARIANT BadInv\n").unwrap();
    let bad_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M13ZeroCluster".to_owned(),
        config_path: dir.join("bad.cfg"),
        spec,
        cfg: bad_cfg,
    };
    let bad_outs = run_real_cluster(&bad_model, 1, 1, 2, false);
    assert!(
        matches!(&bad_outs[0], CheckOutcome::ConfigError(_)),
        "expected ConfigError on failing constant invariant in 0-var cluster spec, got {:?}",
        bad_outs[0]
    );
}

#[test]
fn m1_3_iter2_cluster_tlcset_assume_and_init_sync() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir =
        std::env::temp_dir().join(format!("eistla_cluster_m1_3_iter2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let _cleanup = Cleanup(dir.clone());

    // 1. ASSUME TLCSet(1, 42) + multi-state Init distributed across 2 cluster nodes + constant-shape Inv == TLCGet(1) = 42.
    std::fs::write(
        dir.join("M13ClusterAssumeSet.tla"),
        "\
---- MODULE M13ClusterAssumeSet ----
EXTENDS Naturals, TLC
VARIABLE x
ASSUME TLCSet(1, 42)
Init == x \\in 0..7
Next == x' = (x + 1) % 8
Inv == TLCGet(1) = 42
====
",
    )
    .unwrap();
    let spec1 = Arc::new(
        load_module_graph(&dir, "M13ClusterAssumeSet", &[]).expect("compile M13ClusterAssumeSet"),
    );
    let cfg1 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let model1 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M13ClusterAssumeSet".to_owned(),
        config_path: dir.join("c1.cfg"),
        spec: spec1,
        cfg: cfg1,
    };
    let outs1 = run_real_cluster(&model1, 2, 2, 2, false);
    assert_same_success_counts(&outs1, 8);

    // 2. Init == x \in 0..7 /\ TLCSet(3, 7) -> Next/Inv reading TLCGet(3) across 2 cluster nodes.
    std::fs::write(
        dir.join("M13ClusterInitSet.tla"),
        "\
---- MODULE M13ClusterInitSet ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in 0..7 /\\ TLCSet(3, 7)
Next == x < 9 /\\ x' = x + 1 /\\ TLCSet(3, TLCGet(3) + 1)
Inv == TLCGet(3) >= 7 /\\ x <= 9
====
",
    )
    .unwrap();
    let spec2 = Arc::new(
        load_module_graph(&dir, "M13ClusterInitSet", &[]).expect("compile M13ClusterInitSet"),
    );
    let cfg2 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let model2 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M13ClusterInitSet".to_owned(),
        config_path: dir.join("c2.cfg"),
        spec: spec2,
        cfg: cfg2,
    };
    let outs2 = run_real_cluster(&model2, 2, 1, 2, true);
    assert!(
        outs2
            .iter()
            .all(|o| matches!(o, CheckOutcome::Violated(Violation::Deadlock { .. }, _))),
        "expected Deadlock at x = 9 across both cluster nodes (no TLCGet error), got {outs2:?}"
    );
}

#[test]
fn m2_1_cluster_tlc_scope_exit_and_empty_init() {
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Cluster TlcScopeState: ASSUME diameter=1, Init level=0/diameter=1/distinct=0/queue=0,
    //    Next level=x+1, Inv distinct>=1 /\ diameter>=1.
    std::fs::write(
        dir.join("M21ClusterScope.tla"),
        "\
---- MODULE M21ClusterScope ----
EXTENDS Naturals, TLC
VARIABLE x
ASSUME TLCGet(\"diameter\") = 1
Init ==
    /\\ x = 0
    /\\ TLCGet(\"level\") = 0
    /\\ TLCGet(\"diameter\") = 1
    /\\ TLCGet(\"distinct\") = 0
    /\\ TLCGet(\"queue\") = 0
Next ==
    /\\ x < 2
    /\\ x' = x + 1
    /\\ TLCGet(\"level\") = x + 1
Inv ==
    /\\ TLCGet(\"distinct\") >= 1
    /\\ TLCGet(\"diameter\") >= 1
====
",
    )
    .unwrap();
    let spec1 =
        Arc::new(load_module_graph(&dir, "M21ClusterScope", &[]).expect("compile M21ClusterScope"));
    let cfg1 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let model1 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M21ClusterScope".to_owned(),
        config_path: dir.join("scope.cfg"),
        spec: spec1,
        cfg: cfg1,
    };
    let outs1 = run_real_cluster(&model1, 2, 2, 2, false);
    assert_same_success_counts(&outs1, 3);

    // 2. Cluster TLCSet("exit", TRUE) in Next stops cleanly without Deadlock.
    std::fs::write(
        dir.join("M21ClusterExit.tla"),
        "\
---- MODULE M21ClusterExit ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 5 /\\ x' = x + 1 /\\ (x = 0 => TLCSet(\"exit\", TRUE))
Inv == x <= 5
====
",
    )
    .unwrap();
    let spec2 =
        Arc::new(load_module_graph(&dir, "M21ClusterExit", &[]).expect("compile M21ClusterExit"));
    let cfg2 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let model2 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M21ClusterExit".to_owned(),
        config_path: dir.join("exit.cfg"),
        spec: spec2,
        cfg: cfg2,
    };
    let outs2 = run_real_cluster(&model2, 2, 1, 2, true);
    assert!(
        outs2.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(s)
                if s.states_generated == 2 && s.distinct_states == 2 && s.queue_left == 1
        )),
        "expected clean exit Success (2, 2, 1) across 2 cluster nodes, got {outs2:?}"
    );

    // 3. Empty Init in SPECIFICATION (`Spec == [][TRUE]_<<>>`) yields 0 distinct states in Cluster.
    std::fs::write(
        dir.join("M21ClusterEmptyInit.tla"),
        "\
---- MODULE M21ClusterEmptyInit ----
Spec == [][TRUE]_<<>>
====
",
    )
    .unwrap();
    let spec3 = Arc::new(
        load_module_graph(&dir, "M21ClusterEmptyInit", &[]).expect("compile M21ClusterEmptyInit"),
    );
    let cfg3 = parse_cfg("SPECIFICATION Spec\n").unwrap();
    let model3 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M21ClusterEmptyInit".to_owned(),
        config_path: dir.join("empty.cfg"),
        spec: spec3,
        cfg: cfg3,
    };
    let outs3 = run_real_cluster(&model3, 2, 1, 2, true);
    assert_same_success_counts(&outs3, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m2_1_iter3_cluster_exit_broadcast_and_queue_left() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    // 1. p2_aot_exit_next: stops at step x=1->2 across 2 nodes with (3, 3, 1), never expanding x=2->3.
    std::fs::write(
        dir.join("P2ExitNext.tla"),
        "\
---- MODULE P2ExitNext ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x' = x + 1
====
",
    )
    .unwrap();
    let spec1 = Arc::new(load_module_graph(&dir, "P2ExitNext", &[]).expect("compile P2ExitNext"));
    let cfg1 = parse_cfg("INIT Init\nNEXT Next\n").unwrap();
    let model1 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "P2ExitNext".to_owned(),
        config_path: dir.join("p2.cfg"),
        spec: spec1,
        cfg: cfg1,
    };
    let outs1 = run_real_cluster(&model1, 2, 1, 2, true);
    assert!(
        outs1.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(s)
                if s.states_generated == 3 && s.distinct_states == 3 && s.queue_left == 1
        )),
        "expected (3, 3, 1) across both nodes for P2ExitNext, got {outs1:?}"
    );

    // 2. cluster_exit_chain100: stops at step x=0->1 with (2, 2, 1) and CHECK_DEADLOCK FALSE.
    std::fs::write(
        dir.join("ExitChain100.tla"),
        "\
---- MODULE ExitChain100 ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 0 THEN TLCSet(\"exit\", TRUE) /\\ x' = 1 ELSE x < 100 /\\ x' = x + 1
====
",
    )
    .unwrap();
    let spec2 =
        Arc::new(load_module_graph(&dir, "ExitChain100", &[]).expect("compile ExitChain100"));
    let cfg2 = parse_cfg("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model2 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitChain100".to_owned(),
        config_path: dir.join("chain.cfg"),
        spec: spec2,
        cfg: cfg2,
    };
    let outs2 = run_real_cluster(&model2, 2, 1, 2, false);
    assert!(
        outs2.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(s)
                if s.states_generated == 2 && s.distinct_states == 2 && s.queue_left == 1
        )),
        "expected (2, 2, 1) across both nodes for ExitChain100, got {outs2:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter4_cluster_exit_in_inv_and_violation_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    // 1. exit_in_inv: 2-node and 3-node cluster must preserve unexpanded state (3, 3, 1).
    std::fs::write(
        dir.join("ExitInInv.tla"),
        "\
---- MODULE ExitInInv ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 10 /\\ x' = x + 1
Inv == IF x = 2 THEN TLCSet(\"exit\", TRUE) ELSE TRUE
====
",
    )
    .unwrap();
    let spec1 = Arc::new(load_module_graph(&dir, "ExitInInv", &[]).unwrap());
    let cfg1 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model1 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitInInv".to_owned(),
        config_path: dir.join("inv.cfg"),
        spec: spec1,
        cfg: cfg1,
    };
    for nodes in [2usize, 3usize] {
        let outs = run_real_cluster(&model1, nodes, 1, 2, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Success(s)
                    if s.states_generated == 3 && s.distinct_states == 3 && s.queue_left == 1
            )),
            "exit_in_inv on {nodes} nodes expected (3, 3, 1), got {outs:?}"
        );
    }

    // 2. exit_with_violation: 2-node and 3-node cluster must suppress violation and report (3, 3, 0).
    std::fs::write(
        dir.join("ExitWithViol.tla"),
        "\
---- MODULE ExitWithViol ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x' = x + 1
Inv == x < 2
====
",
    )
    .unwrap();
    let spec2 = Arc::new(load_module_graph(&dir, "ExitWithViol", &[]).unwrap());
    let cfg2 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model2 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitWithViol".to_owned(),
        config_path: dir.join("viol.cfg"),
        spec: spec2,
        cfg: cfg2,
    };
    for nodes in [2usize, 3usize] {
        let outs = run_real_cluster(&model2, nodes, 1, 2, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Success(s)
                    if s.states_generated == 3 && s.distinct_states == 3 && s.queue_left == 0
            )),
            "exit_with_violation on {nodes} nodes expected (3, 3, 0), got {outs:?}"
        );
    }

    // 3. two_succ_viol_first: invariant violation before TLCSet("exit", TRUE) must still fail on 2 and 3 nodes.
    std::fs::write(
        dir.join("TwoSuccViolFirst.tla"),
        "\
---- MODULE TwoSuccViolFirst ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x' = x + 1
Inv == x < 2
====
",
    )
    .unwrap();
    let spec3 = Arc::new(load_module_graph(&dir, "TwoSuccViolFirst", &[]).unwrap());
    let cfg3 = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model3 = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "TwoSuccViolFirst".to_owned(),
        config_path: dir.join("two.cfg"),
        spec: spec3,
        cfg: cfg3,
    };
    for nodes in [2usize, 3usize] {
        let outs = run_real_cluster(&model3, nodes, 1, 2, false);
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Violated(Violation::Invariant { .. }, _))),
            "two_succ_viol_first on {nodes} nodes expected Violated(Invariant), got {outs:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter5_cluster_constraint_exit_and_inline_spec_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i5_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    std::fs::write(
        dir.join("Iter5Cluster.tla"),
        "\
---- MODULE Iter5Cluster ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
NextPlain == x' = x + 1
NextExitViol == IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x' = x + 1
NextTwoViolFirst == IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x' = x + 1
SpecViolFirst == Init /\\ [][IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x < 10 /\\ x' = x + 1]_x
SpecExitViol == Init /\\ [][IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x < 10 /\\ x' = x + 1]_x
Inv == x < 2
C_pass == x >= 0
C_excl == x < 2
AC_pass == x' >= 0
AC_excl == x' < 2
====
",
    )
    .unwrap();
    let spec = Arc::new(load_module_graph(&dir, "Iter5Cluster", &[]).unwrap());

    let run_success_case = |cfg_name: &str, cfg_text: &str, generated: u64, dist: u64, q: usize| {
        let cfg = parse_cfg(cfg_text).unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: "Iter5Cluster".to_owned(),
            config_path: dir.join(cfg_name),
            spec: Arc::clone(&spec),
            cfg,
        };
        for nodes in [2usize, 3usize] {
            let outs = run_real_cluster(&model, nodes, 1, 2, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Success(s)
                        if s.states_generated == generated
                            && s.distinct_states == dist
                            && s.queue_left == q
                )),
                "{cfg_name} on {nodes} nodes expected ({generated}, {dist}, {q}), got {outs:?}"
            );
        }
    };

    let run_viol_case = |cfg_name: &str, cfg_text: &str| {
        let cfg = parse_cfg(cfg_text).unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: "Iter5Cluster".to_owned(),
            config_path: dir.join(cfg_name),
            spec: Arc::clone(&spec),
            cfg,
        };
        for nodes in [2usize, 3usize] {
            let outs = run_real_cluster(&model, nodes, 1, 2, false);
            assert!(
                outs.iter()
                    .all(|o| matches!(o, CheckOutcome::Violated(Violation::Invariant { .. }, _))),
                "{cfg_name} on {nodes} nodes expected Violated(Invariant), got {outs:?}"
            );
        }
    };

    run_success_case(
        "constraint_exit_with_viol.cfg",
        "INIT Init\nNEXT NextExitViol\nINVARIANT Inv\nCONSTRAINT C_pass\nCHECK_DEADLOCK FALSE\n",
        3,
        3,
        0,
    );
    run_success_case(
        "action_constraint_exit_with_viol.cfg",
        "INIT Init\nNEXT NextExitViol\nINVARIANT Inv\nACTION_CONSTRAINT AC_pass\nCHECK_DEADLOCK FALSE\n",
        3,
        3,
        0,
    );
    run_success_case(
        "constraint_exit_excl.cfg",
        "INIT Init\nNEXT NextExitViol\nINVARIANT Inv\nCONSTRAINT C_excl\nCHECK_DEADLOCK FALSE\n",
        3,
        2,
        0,
    );
    run_success_case(
        "spec_next_expr_exit_with_viol.cfg",
        "SPECIFICATION SpecExitViol\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        3,
        3,
        0,
    );
    run_viol_case(
        "constraint_excludes_inv_viol.cfg",
        "INIT Init\nNEXT NextPlain\nINVARIANT Inv\nCONSTRAINT C_excl\nCHECK_DEADLOCK FALSE\n",
    );
    run_viol_case(
        "ac_excludes_inv_viol.cfg",
        "INIT Init\nNEXT NextPlain\nINVARIANT Inv\nACTION_CONSTRAINT AC_excl\nCHECK_DEADLOCK FALSE\n",
    );
    run_viol_case(
        "constraint_two_succ_viol_first.cfg",
        "INIT Init\nNEXT NextTwoViolFirst\nINVARIANT Inv\nCONSTRAINT C_pass\nCHECK_DEADLOCK FALSE\n",
    );
    run_viol_case(
        "spec_next_expr_two_succ_viol_first.cfg",
        "SPECIFICATION SpecViolFirst\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter6_cluster_dup_state_constraint_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i6_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    std::fs::write(
        dir.join("Iter6DupCluster.tla"),
        "\
---- MODULE Iter6DupCluster ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
NextCycle == x' = (x + 1) % 3
NextDupBeforeExit ==
    IF x = 2
    THEN (x' = 0) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3)
    ELSE x' = x + 1
NextDupOnExit ==
    IF x = 2
    THEN (TLCSet(\"exit\", TRUE) /\\ x' = 0) \\/ (x' = 4)
    ELSE x' = x + 1
NextTwoViolFirst ==
    IF x = 1
    THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3)
    ELSE x' = x + 1
InvLevel == (x = 0) => (TLCGet(\"level\") <= 1)
InvLt2 == x < 2
C_ge0 == x >= 0
AC_ge0 == x' >= 0
====
",
    )
    .unwrap();
    let spec = Arc::new(load_module_graph(&dir, "Iter6DupCluster", &[]).unwrap());

    let run_success_case = |cfg_name: &str, cfg_text: &str, generated: u64, dist: u64, q: usize| {
        let cfg = parse_cfg(cfg_text).unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: "Iter6DupCluster".to_owned(),
            config_path: dir.join(cfg_name),
            spec: Arc::clone(&spec),
            cfg,
        };
        let bfs_ref = run_single_node_reference(&model, false);
        assert!(
            matches!(
                bfs_ref,
                CheckOutcome::Success(ref s)
                    if s.states_generated == generated
                        && s.distinct_states == dist
                        && s.queue_left == q
            ),
            "{cfg_name} single-node BFS reference expected ({generated}, {dist}, {q}), got {bfs_ref:?}"
        );
        for nodes in [2usize, 3usize] {
            let outs = run_real_cluster(&model, nodes, 1, 2, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Success(s)
                        if s.states_generated == generated
                            && s.distinct_states == dist
                            && s.queue_left == q
                )),
                "{cfg_name} on {nodes} nodes expected ({generated}, {dist}, {q}), got {outs:?}"
            );
        }
    };

    let run_viol_case = |cfg_name: &str, cfg_text: &str| {
        let cfg = parse_cfg(cfg_text).unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: "Iter6DupCluster".to_owned(),
            config_path: dir.join(cfg_name),
            spec: Arc::clone(&spec),
            cfg,
        };
        let bfs_ref = run_single_node_reference(&model, false);
        assert!(
            matches!(
                bfs_ref,
                CheckOutcome::Violated(Violation::Invariant { .. }, _)
            ),
            "{cfg_name} single-node BFS reference expected Violated(Invariant), got {bfs_ref:?}"
        );
        for nodes in [2usize, 3usize] {
            let outs = run_real_cluster(&model, nodes, 1, 2, false);
            assert!(
                outs.iter()
                    .all(|o| matches!(o, CheckOutcome::Violated(Violation::Invariant { .. }, _))),
                "{cfg_name} on {nodes} nodes expected Violated(Invariant), got {outs:?}"
            );
        }
    };

    // dup_state_with_constraint_level_le_1
    run_success_case(
        "dup_state_with_constraint_level_le_1.cfg",
        "INIT Init\nNEXT NextCycle\nINVARIANT InvLevel\nCONSTRAINT C_ge0\nCHECK_DEADLOCK FALSE\n",
        4,
        3,
        0,
    );
    // dup_state_with_action_constraint_level_le_1
    run_success_case(
        "dup_state_with_action_constraint_level_le_1.cfg",
        "INIT Init\nNEXT NextCycle\nINVARIANT InvLevel\nACTION_CONSTRAINT AC_ge0\nCHECK_DEADLOCK FALSE\n",
        4,
        3,
        0,
    );
    // dup_state_no_constraint_level_le_1 (control)
    run_success_case(
        "dup_state_no_constraint_level_le_1.cfg",
        "INIT Init\nNEXT NextCycle\nINVARIANT InvLevel\nCHECK_DEADLOCK FALSE\n",
        4,
        3,
        0,
    );
    // dup_state_after_exit_level_inv (duplicate before exit in same Next) with and without CONSTRAINT
    run_success_case(
        "dup_state_after_exit_level_inv_constraint.cfg",
        "INIT Init\nNEXT NextDupBeforeExit\nINVARIANT InvLevel\nCONSTRAINT C_ge0\nCHECK_DEADLOCK FALSE\n",
        5,
        4,
        1,
    );
    run_success_case(
        "dup_state_after_exit_level_inv_no_constraint.cfg",
        "INIT Init\nNEXT NextDupBeforeExit\nINVARIANT InvLevel\nCHECK_DEADLOCK FALSE\n",
        5,
        4,
        1,
    );
    // dup_state_on_exit_level_inv (duplicate on exiting disjunct followed by another disjunct)
    run_success_case(
        "dup_state_on_exit_level_inv_constraint.cfg",
        "INIT Init\nNEXT NextDupOnExit\nINVARIANT InvLevel\nCONSTRAINT C_ge0\nCHECK_DEADLOCK FALSE\n",
        5,
        4,
        1,
    );
    // constraint_two_succ_viol_first across 2-node and 3-node clusters
    run_viol_case(
        "constraint_two_succ_viol_first.cfg",
        "INIT Init\nNEXT NextTwoViolFirst\nINVARIANT InvLt2\nCONSTRAINT C_ge0\nCHECK_DEADLOCK FALSE\n",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter7_cluster_race1a_multi_init_barrier_and_batch_delay() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m2_1_i7_race1a_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    std::fs::write(
        dir.join("Race1A.tla"),
        "\
---- MODULE Race1A ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in 0..9
Next ==
    \\/ (x \\in 1..9 /\\ x' = 0)
    \\/ (x \\in 1..9 /\\ TLCSet(\"exit\", TRUE) /\\ x' = x + 100)
Inv == (x = 0) => (TLCGet(\"level\") = 0)
C_ge0 == x >= 0
====
",
    )
    .unwrap();
    let spec = Arc::new(load_module_graph(&dir, "Race1A", &[]).unwrap());

    for (cfg_name, cfg_text) in [
        (
            "Race1A.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        ),
        (
            "Race1A_C.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C_ge0\nCHECK_DEADLOCK FALSE\n",
        ),
    ] {
        let cfg = parse_cfg(cfg_text).unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: "Race1A".to_owned(),
            config_path: dir.join(cfg_name),
            spec: Arc::clone(&spec),
            cfg,
        };
        let bfs_ref_1w = {
            let (eval, ctx) = make_eval_ctx(&model);
            let cfg_1w = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: None,
                work_dir: model.specs_dir.clone(),
                config_path: model.config_path.clone(),
                root_module: model.root_module.clone(),
                ..RunConfig::default()
            };
            run_bfs(&eval, &ctx, &cfg_1w)
        };
        assert!(
            matches!(
                bfs_ref_1w,
                CheckOutcome::Success(ref s)
                    if s.states_generated == 12
                        && s.distinct_states == 11
                        && s.queue_left == 9
            ),
            "{cfg_name} 1-worker BFS reference expected (12, 11, 9), got {bfs_ref_1w:?}"
        );
        let bfs_ref_2w = run_single_node_reference(&model, false);
        assert!(
            matches!(bfs_ref_2w, CheckOutcome::Success(_)),
            "{cfg_name} 2-worker BFS reference expected Success, got {bfs_ref_2w:?}"
        );

        for nodes in [2usize, 3usize] {
            for trial in 0..10 {
                let outs = run_real_cluster(&model, nodes, 1, 2, false);
                assert!(
                    outs.iter().all(|o| matches!(
                        o,
                        CheckOutcome::Success(s)
                            if s.states_generated >= 12
                                && s.distinct_states >= 11
                                && s.max_depth == 1
                    )),
                    "{cfg_name} default opts trial {trial} on {nodes} nodes expected Success, got {outs:?}"
                );
            }
            let delayed_opts = ClusterRunOptions {
                batch_delay: Duration::from_millis(20),
                ..ClusterRunOptions::default()
            };
            for trial in 0..5 {
                let outs = run_real_cluster_with_options(&model, nodes, 1, 2, false, delayed_opts);
                assert!(
                    outs.iter().all(|o| matches!(
                        o,
                        CheckOutcome::Success(s)
                            if s.states_generated >= 12
                                && s.distinct_states >= 11
                                && s.max_depth == 1
                    )),
                    "{cfg_name} batch_delay=20ms trial {trial} on {nodes} nodes expected Success, got {outs:?}"
                );
            }
        }
    }
}

fn find_int_owned_by(num_nodes: usize, desired_owner: usize, start: i64, excluded: &[i64]) -> i64 {
    let mut x = start;
    loop {
        if !excluded.contains(&x) {
            let fp = State(Box::new([Value::Int(x)]))
                .fingerprint128()
                .expect("int state fp");
            if owner_for_fp(fp, num_nodes) == desired_owner {
                return x;
            }
        }
        x += 1;
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter7_cluster_pre_exit_parent_shortening_provenance() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct ProvenanceWrapper {
        inner: HirEvaluator,
        target_x: i64,
        init_b_x: i64,
        depth2_checked: Arc<(Mutex<bool>, Condvar)>,
        inv_on_target_count: Arc<AtomicUsize>,
    }
    impl SpecEvaluator for ProvenanceWrapper {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            let res = self
                .inner
                .eval_op(ctx, op, state, next_state, in_prime, args)?;
            if self.inner.spec().op(op).name == "Inv"
                && state.first() == Some(&Value::Int(self.target_x))
            {
                self.inv_on_target_count.fetch_add(1, Ordering::SeqCst);
                let (lock, cv) = &*self.depth2_checked;
                let mut done = lock.lock().unwrap();
                *done = true;
                cv.notify_all();
            }
            Ok(res)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            if state.0.first() == Some(&Value::Int(self.init_b_x)) {
                let (lock, cv) = &*self.depth2_checked;
                let mut done = lock.lock().unwrap();
                while !*done {
                    done = cv.wait(done).unwrap();
                }
            }
            let mut yielded_target = false;
            self.inner
                .generate_next_with(ctx, next_op, state, &mut |tr| {
                    if state.0.first() == Some(&Value::Int(self.init_b_x))
                        && tr.state.0.first() == Some(&Value::Int(self.target_x))
                    {
                        yielded_target = true;
                        return sink(tr);
                    }
                    if yielded_target && state.0.first() == Some(&Value::Int(self.init_b_x)) {
                        // Allow Node 1 to ingest the depth=1 TARGET batch before Node 0 hits exit
                        // so ingest_state's parent-shortening path actively executes before fetch_parent.
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    sink(tr)
                })
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m2_1_i7_shorten_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let init_a = find_int_owned_by(2, 1, 10, &[]);
    let mid = find_int_owned_by(2, 1, 20, &[init_a]);
    let target = find_int_owned_by(2, 1, 30, &[init_a, mid]);
    let init_b = find_int_owned_by(2, 0, 100, &[init_a, mid, target]);
    let exit_st = find_int_owned_by(2, 0, 200, &[init_a, mid, target, init_b]);

    std::fs::write(
        dir.join("PreExitShorten.tla"),
        format!(
            "\
---- MODULE PreExitShorten ----
EXTENDS Integers, TLC
VARIABLE x
Init == x \\in {{{init_a}, {init_b}}}
Next ==
    \\/ (x = {init_a} /\\ x' = {mid})
    \\/ (x = {mid} /\\ x' = {target})
    \\/ (x = {init_b} /\\ ((x' = {target}) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = {exit_st})))
Inv == (x = {target}) => (TLCGet(\"level\") >= 2)
====
"
        ),
    )
    .unwrap();
    let spec = Arc::new(load_module_graph(&dir, "PreExitShorten", &[]).unwrap());
    let cfg = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "PreExitShorten".to_owned(),
        config_path: dir.join("PreExitShorten.cfg"),
        spec,
        cfg,
    };

    let (listeners, addrs) = bind_ephemeral_listeners(2);
    let depth2_checked = Arc::new((Mutex::new(false), Condvar::new()));
    let inv_on_target_count = Arc::new(AtomicUsize::new(0));
    let opts = ClusterRunOptions::default();
    let outcomes: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(2);
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs.clone(),
                    node_id,
                    batch_size: 1,
                }),
                work_dir: model.specs_dir.clone(),
                config_path: model.config_path.clone(),
                root_module: model.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &model;
            let d2 = Arc::clone(&depth2_checked);
            let cnt = Arc::clone(&inv_on_target_count);
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = ProvenanceWrapper {
                    inner,
                    target_x: target,
                    init_b_x: init_b,
                    depth2_checked: d2,
                    inv_on_target_count: cnt,
                };
                run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, opts)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });

    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(_))),
        "PreExitShorten expected Success across all nodes, got {outcomes:?}"
    );
    assert_eq!(
        inv_on_target_count.load(Ordering::SeqCst),
        1,
        "TARGET must be evaluated once at depth=2 and never re-evaluated at depth=1 after parent shortening"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter7_cluster_visited_only_and_same_step_remote_dup_under_exit() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    type SyncSignal = Arc<(Mutex<bool>, Condvar)>;
    type BarrierHook = Option<(i64, SyncSignal, SyncSignal)>;
    struct CountAndBarrierWrapper {
        inner: HirEvaluator,
        watch_x: i64,
        inv_count: Arc<AtomicUsize>,
        wait_on_x: BarrierHook,
        signal_on_x: BarrierHook,
    }
    impl SpecEvaluator for CountAndBarrierWrapper {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            if self.inner.spec().op(op).name == "Inv"
                && state.first() == Some(&Value::Int(self.watch_x))
            {
                self.inv_count.fetch_add(1, Ordering::SeqCst);
            }
            self.inner
                .eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            if let Some((wx, entered_pair, done_pair)) = &self.wait_on_x
                && state.0.first() == Some(&Value::Int(*wx))
            {
                {
                    let (elock, ecv) = &**entered_pair;
                    let mut entered = elock.lock().unwrap();
                    *entered = true;
                    ecv.notify_all();
                }
                let (dlock, dcv) = &**done_pair;
                let mut ready = dlock.lock().unwrap();
                while !*ready {
                    ready = dcv.wait(ready).unwrap();
                }
                // Give Node 0's skip_enqueue batch time to reach Node 1 before Node 2 runs.
                std::thread::sleep(Duration::from_millis(25));
            }
            if let Some((sx, entered_pair, _)) = &self.signal_on_x
                && state.0.first() == Some(&Value::Int(*sx))
            {
                let (elock, ecv) = &**entered_pair;
                let mut entered = elock.lock().unwrap();
                while !*entered {
                    entered = ecv.wait(entered).unwrap();
                }
            }
            let res = self.inner.generate_next_with(ctx, next_op, state, sink);
            if let Some((sx, _, done_pair)) = &self.signal_on_x
                && state.0.first() == Some(&Value::Int(*sx))
            {
                let (lock, cv) = &**done_pair;
                let mut ready = lock.lock().unwrap();
                *ready = true;
                cv.notify_all();
            }
            res
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m2_1_i7_vo_dup_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    // Part A: same-step remote duplicate under tlc_exit_requested() with batch_delay=20ms.
    let init_0 = find_int_owned_by(2, 0, 1, &[]);
    let remote_target = find_int_owned_by(2, 1, 10, &[init_0]);
    std::fs::write(
        dir.join("SameStepRemoteDup.tla"),
        format!(
            "\
---- MODULE SameStepRemoteDup ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = {init_0}
Next ==
    \\/ (TLCSet(\"exit\", TRUE) /\\ x' = {remote_target})
    \\/ (x' = {remote_target})
Inv == x >= 0
====
"
        ),
    )
    .unwrap();
    let spec_dup = Arc::new(load_module_graph(&dir, "SameStepRemoteDup", &[]).unwrap());
    let cfg_dup = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model_dup = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "SameStepRemoteDup".to_owned(),
        config_path: dir.join("SameStepRemoteDup.cfg"),
        spec: spec_dup,
        cfg: cfg_dup,
    };

    let ref_inv_count = Arc::new(AtomicUsize::new(0));
    let ref_out = {
        let (inner, ctx) = make_eval_ctx(&model_dup);
        let eval = CountAndBarrierWrapper {
            inner,
            watch_x: remote_target,
            inv_count: Arc::clone(&ref_inv_count),
            wait_on_x: None,
            signal_on_x: None,
        };
        let cfg_ref = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 0,
            check_deadlock: false,
            tool_mode: false,
            lncheck: String::new(),
            cluster: None,
            work_dir: model_dup.specs_dir.clone(),
            config_path: model_dup.config_path.clone(),
            root_module: model_dup.root_module.clone(),
            ..RunConfig::default()
        };
        run_bfs(&eval, &ctx, &cfg_ref)
    };
    assert!(
        matches!(
            ref_out,
            CheckOutcome::Success(ref s)
                if s.states_generated == 3 && s.distinct_states == 2 && s.queue_left == 1
        ),
        "single-node reference expected Success(3, 2, 1), got {ref_out:?}"
    );
    assert_eq!(ref_inv_count.load(Ordering::SeqCst), 1);

    let (listeners_dup, addrs_dup) = bind_ephemeral_listeners(2);
    let dup_inv_count = Arc::new(AtomicUsize::new(0));
    let delayed_opts = ClusterRunOptions {
        batch_delay: Duration::from_millis(20),
        ..ClusterRunOptions::default()
    };
    let outs_dup: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(2);
        for (node_id, listener) in listeners_dup.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs_dup.clone(),
                    node_id,
                    batch_size: 2,
                }),
                work_dir: model_dup.specs_dir.clone(),
                config_path: model_dup.config_path.clone(),
                root_module: model_dup.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &model_dup;
            let cnt = Arc::clone(&dup_inv_count);
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = CountAndBarrierWrapper {
                    inner,
                    watch_x: remote_target,
                    inv_count: cnt,
                    wait_on_x: None,
                    signal_on_x: None,
                };
                run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, delayed_opts)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });
    assert!(
        outs_dup.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(s)
                if s.states_generated == 3 && s.distinct_states == 2 && s.queue_left == 1
        )),
        "SameStepRemoteDup expected Success(3, 2, 1), got {outs_dup:?}"
    );
    assert_eq!(
        dup_inv_count.load(Ordering::SeqCst),
        1,
        "same-step remote duplicate under exit must evaluate Inv only once"
    );

    // Part B: 3-node cross-node ingest_visited_only visibility via fetch_parent.
    // Node 0 expands init_a -> visited_only(bad_remote on Node 1).
    // Node 2 waits until Node 0 finishes init_a (and Node 1 ingests visited_only),
    // then expands init_b -> pre_exit(bad_remote on Node 1) \/ (TLCSet("exit", TRUE) /\ exit_st).
    // fetch_parent(bad_remote) on Node 1 must return in_visited=true so Node 2 skips Inv(bad_remote).
    let init_a = find_int_owned_by(3, 0, 1, &[]);
    let init_b = find_int_owned_by(3, 2, 10, &[init_a]);
    let exit_st = find_int_owned_by(3, 2, 20, &[init_a, init_b]);
    let bad_remote = find_int_owned_by(3, 1, -100, &[]);
    std::fs::write(
        dir.join("VisitedOnlyCrossNode.tla"),
        format!(
            "\
---- MODULE VisitedOnlyCrossNode ----
EXTENDS Integers, TLC
VARIABLE x
Init == x \\in {{{init_a}, {init_b}}}
Next ==
    \\/ (x = {init_a} /\\ TLCSet(\"exit\", TRUE) /\\ x' = {bad_remote})
    \\/ (x = {init_b} /\\ ((x' = {bad_remote}) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = {exit_st})))
Inv == x >= 0
====
"
        ),
    )
    .unwrap();
    let spec_vo = Arc::new(load_module_graph(&dir, "VisitedOnlyCrossNode", &[]).unwrap());
    let cfg_vo = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let model_vo = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "VisitedOnlyCrossNode".to_owned(),
        config_path: dir.join("VisitedOnlyCrossNode.cfg"),
        spec: spec_vo,
        cfg: cfg_vo,
    };

    let (listeners_vo, addrs_vo) = bind_ephemeral_listeners(3);
    let vo_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let vo_done = Arc::new((Mutex::new(false), Condvar::new()));
    let vo_inv_count = Arc::new(AtomicUsize::new(0));
    let vo_opts = ClusterRunOptions::default();
    let outs_vo: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(3);
        for (node_id, listener) in listeners_vo.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs_vo.clone(),
                    node_id,
                    batch_size: 1,
                }),
                work_dir: model_vo.specs_dir.clone(),
                config_path: model_vo.config_path.clone(),
                root_module: model_vo.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &model_vo;
            let cnt = Arc::clone(&vo_inv_count);
            let entered_pair = Arc::clone(&vo_entered);
            let done_pair = Arc::clone(&vo_done);
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = CountAndBarrierWrapper {
                    inner,
                    watch_x: bad_remote,
                    inv_count: cnt,
                    wait_on_x: Some((init_b, Arc::clone(&entered_pair), Arc::clone(&done_pair))),
                    signal_on_x: Some((init_a, entered_pair, done_pair)),
                };
                run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, vo_opts)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });
    assert!(*vo_entered.0.lock().unwrap());
    assert!(*vo_done.0.lock().unwrap());
    assert!(
        outs_vo
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(_))),
        "VisitedOnlyCrossNode expected Success across all 3 nodes, got {outs_vo:?}"
    );
    assert_eq!(
        vo_inv_count.load(Ordering::SeqCst),
        1,
        "bad_remote must be evaluated once by Node 0 during exit (suppressed) and skipped via in_visited on Node 2"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter8_cluster_pre_exit_inv_checked_and_transition_order_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct RemoteBarrierWrapper {
        inner: HirEvaluator,
        init_a: i64,
        init_b: i64,
        init_a_done: Arc<(Mutex<bool>, Condvar)>,
    }
    impl SpecEvaluator for RemoteBarrierWrapper {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.inner
                .eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            if state.0.first() == Some(&Value::Int(self.init_b)) {
                let (lock, cv) = &*self.init_a_done;
                let mut done = lock.lock().unwrap();
                while !*done {
                    done = cv.wait(done).unwrap();
                }
            }
            let res = self.inner.generate_next_with(ctx, next_op, state, sink);
            if state.0.first() == Some(&Value::Int(self.init_a)) {
                let (lock, cv) = &*self.init_a_done;
                let mut done = lock.lock().unwrap();
                *done = true;
                cv.notify_all();
            }
            res
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i8_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    // 1. DetMissed & Min2 across 1-node, 2-node, 3-node (with batch=1, batch=256, and batch_delay=20ms).
    std::fs::write(
        dir.join("DetMissed.tla"),
        "\
---- MODULE DetMissed ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in {0, 1, 2, 3, 4}
Next ==
    \\/ (x \\in {0, 1, 2} /\\ x' = 100)
    \\/ (x \\in {3, 4} /\\ ((x' = 100) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = x + 200)))
Inv == x # 100
====
",
    )
    .unwrap();
    let det_spec = Arc::new(load_module_graph(&dir, "DetMissed", &[]).unwrap());
    let det_cfg = parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap();
    let det_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "DetMissed".to_owned(),
        config_path: dir.join("DetMissed.cfg"),
        spec: det_spec,
        cfg: det_cfg,
    };
    assert!(matches!(
        run_single_node_reference(&det_model, false),
        CheckOutcome::Violated(Violation::Invariant { ref name, .. }, _) if name == "Inv"
    ));
    for (nodes, batch) in [(1usize, 256usize), (2, 1), (2, 256), (3, 2), (3, 256)] {
        for trial in 0..5 {
            let outs = run_real_cluster(&det_model, nodes, 1, batch, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "DetMissed trial {trial} on n={nodes} batch={batch} expected Invariant(Inv), got {outs:?}"
            );
        }
    }
    let delayed_opts = ClusterRunOptions {
        batch_delay: Duration::from_millis(20),
        ..ClusterRunOptions::default()
    };
    let det_delayed = run_real_cluster_with_options(&det_model, 3, 1, 256, false, delayed_opts);
    assert!(det_delayed.iter().all(|o| matches!(
        o,
        CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
    )));

    // 2. Min2 variants ({0, 4} and {1, 3}).
    for (mod_name, a, b) in [("Min2A", 0, 4), ("Min2B", 1, 3)] {
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in {{{a}, {b}}}
Next ==
    \\/ (x = {a} /\\ x' = 100)
    \\/ (x = {b} /\\ ((x' = 100) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = {b} + 200)))
Inv == x # 100
====
"
            ),
        )
        .unwrap();
        let spec = Arc::new(load_module_graph(&dir, mod_name, &[]).unwrap());
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.to_owned(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec,
            cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
        };
        for nodes in [1usize, 2, 3] {
            let outs = run_real_cluster(&model, nodes, 1, 256, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "{mod_name} on {nodes} nodes expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    // 3. Deterministic 3-node MissedRemoteViol:
    //    Node 0 (init_a) dispatches viol_remote (owned by Node 1) without exiting.
    //    Node 2 (init_b) waits until Node 0 has queued viol_remote to Node 1, then generates
    //    viol_remote followed by TLCSet("exit", TRUE) /\ exit_st. Even while viol_remote is
    //    still unpopped on Node 1 (batch_delay=20ms), Node 2 must catch Inv(viol_remote).
    let init_a = find_int_owned_by(3, 0, 1, &[]);
    let init_b = find_int_owned_by(3, 2, 10, &[init_a]);
    let exit_st = find_int_owned_by(3, 2, 20, &[init_a, init_b]);
    let viol_remote = find_int_owned_by(3, 1, 100, &[]);
    std::fs::write(
        dir.join("MissedRemoteViol.tla"),
        format!(
            "\
---- MODULE MissedRemoteViol ----
EXTENDS Integers, TLC
VARIABLE x
Init == x \\in {{{init_a}, {init_b}}}
Next ==
    \\/ (x = {init_a} /\\ x' = {viol_remote})
    \\/ (x = {init_b} /\\ ((x' = {viol_remote}) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = {exit_st})))
Inv == x # {viol_remote}
====
"
        ),
    )
    .unwrap();
    let missed_spec = Arc::new(load_module_graph(&dir, "MissedRemoteViol", &[]).unwrap());
    let missed_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "MissedRemoteViol".to_owned(),
        config_path: dir.join("MissedRemoteViol.cfg"),
        spec: missed_spec,
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    let (listeners_mr, addrs_mr) = bind_ephemeral_listeners(3);
    let init_a_done = Arc::new((Mutex::new(false), Condvar::new()));
    let outs_mr: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(3);
        for (node_id, listener) in listeners_mr.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs_mr.clone(),
                    node_id,
                    batch_size: 256,
                }),
                work_dir: missed_model.specs_dir.clone(),
                config_path: missed_model.config_path.clone(),
                root_module: missed_model.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &missed_model;
            let done_flag = Arc::clone(&init_a_done);
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = RemoteBarrierWrapper {
                    inner,
                    init_a,
                    init_b,
                    init_a_done: done_flag,
                };
                run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, delayed_opts)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });
    assert!(
        outs_mr.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
        )),
        "MissedRemoteViol expected Invariant(Inv) across all 3 nodes, got {outs_mr:?}"
    );

    // 4. TwoSuccErr: in_model Inv violation precedes !in_model Inv eval failure (both local and remote tr1).
    let init0 = find_int_owned_by(2, 0, 0, &[]);
    let local_tr1 = find_int_owned_by(2, 0, 1, &[init0]);
    let remote_tr1 = find_int_owned_by(2, 1, 1, &[init0, local_tr1]);
    let filtered_tr2 = 10_000i64;
    for (case_name, tr1_val) in [("LocalTr1", local_tr1), ("RemoteTr1", remote_tr1)] {
        let mod_name = format!("TwoSuccErr{case_name}");
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Naturals
VARIABLE x
Init == x = {init0}
Next == (x' = {tr1_val}) \\/ (x' = {filtered_tr2})
C == x < {filtered_tr2}
Inv == (x = {tr1_val} => FALSE) /\\ (x = {filtered_tr2} => ((1 \\div 0) = 0))
====
"
            ),
        )
        .unwrap();
        let spec = Arc::new(load_module_graph(&dir, &mod_name, &[]).unwrap());
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.clone(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec,
            cfg: parse_cfg(
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap(),
        };
        let ref_out = run_single_node_reference(&model, false);
        assert!(
            matches!(
                ref_out,
                CheckOutcome::Violated(Violation::Invariant { ref name, .. }, _) if name == "Inv"
            ),
            "{mod_name} single-node ref expected Invariant(Inv), got {ref_out:?}"
        );
        for nodes in [1usize, 2, 3] {
            let outs = run_real_cluster(&model, nodes, 1, 256, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "{mod_name} on {nodes} nodes expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    // 5. TwoViolActionProp: Inv violation precedes ActionProperty violation (both local and remote tr1).
    for (case_name, tr1_val) in [("LocalTr1", local_tr1), ("RemoteTr1", remote_tr1)] {
        let mod_name = format!("TwoViolActionProp{case_name}");
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Naturals
VARIABLE x
Init == x = {init0}
Next == (x' = {tr1_val}) \\/ (x' = {filtered_tr2})
Inv == x = {init0}
ActionPropNo2 == [][x' # {filtered_tr2}]_x
====
"
            ),
        )
        .unwrap();
        let spec = Arc::new(load_module_graph(&dir, &mod_name, &[]).unwrap());
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.clone(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec,
            cfg: parse_cfg(
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY ActionPropNo2\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap(),
        };
        let ref_out = run_single_node_reference(&model, false);
        assert!(
            matches!(
                ref_out,
                CheckOutcome::Violated(Violation::Invariant { ref name, .. }, _) if name == "Inv"
            ),
            "{mod_name} single-node ref expected Invariant(Inv), got {ref_out:?}"
        );
        for nodes in [1usize, 2, 3] {
            let outs = run_real_cluster(&model, nodes, 1, 256, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "{mod_name} on {nodes} nodes expected Invariant(Inv), got {outs:?}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter9_cluster_exit_race_and_action_prop_order_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct RemoteDispatchBarrier {
        inner: HirEvaluator,
        first_x: i64,
        second_x: i64,
        first_done: Arc<(Mutex<bool>, Condvar)>,
    }
    impl SpecEvaluator for RemoteDispatchBarrier {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.inner
                .eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            if state.0.first() == Some(&Value::Int(self.second_x)) {
                let (lock, cv) = &*self.first_done;
                let mut ready = lock.lock().unwrap();
                while !*ready {
                    ready = cv.wait(ready).unwrap();
                }
            }
            let res = self.inner.generate_next_with(ctx, next_op, state, sink);
            if state.0.first() == Some(&Value::Int(self.first_x)) {
                let (lock, cv) = &*self.first_done;
                let mut ready = lock.lock().unwrap();
                *ready = true;
                cv.notify_all();
            }
            res
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    struct SlowInvDeadlockWrapper {
        inner: HirEvaluator,
        watch_x: i64,
        pause_ms: u64,
    }
    impl SpecEvaluator for SlowInvDeadlockWrapper {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            if self.inner.spec().op(op).name == "Inv"
                && state.first() == Some(&Value::Int(self.watch_x))
            {
                std::thread::sleep(Duration::from_millis(self.pause_ms));
            }
            self.inner
                .eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            self.inner.generate_next_with(ctx, next_op, state, sink)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i9_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());
    let delayed_opts = ClusterRunOptions {
        batch_delay: Duration::from_millis(20),
        ..ClusterRunOptions::default()
    };

    // 1. VisitedOnlyClobber (literal + deterministic remote owner) must report Invariant(Inv).
    std::fs::write(
        dir.join("VisitedOnlyClobber.tla"),
        "\
---- MODULE VisitedOnlyClobber ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in {1, 2}
Next ==
    \\/ (x = 1 /\\ x' = 101)
    \\/ (x = 2 /\\ TLCSet(\"exit\", TRUE) /\\ x' = 101)
Inv == x # 101
====
",
    )
    .unwrap();
    let vo_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "VisitedOnlyClobber".to_owned(),
        config_path: dir.join("VisitedOnlyClobber.cfg"),
        spec: Arc::new(load_module_graph(&dir, "VisitedOnlyClobber", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for (nodes, batch) in [(1usize, 256usize), (2, 1), (2, 256), (3, 1), (3, 256)] {
        let outs = if nodes == 1 {
            run_real_cluster(&vo_model, 1, 1, batch, false)
        } else {
            let (listeners, addrs) = bind_ephemeral_listeners(nodes);
            let first_done = Arc::new((Mutex::new(false), Condvar::new()));
            let opts = ClusterRunOptions {
                batch_delay: Duration::ZERO,
                ..ClusterRunOptions::default()
            };
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(nodes);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let cfg_run = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 0,
                        check_deadlock: false,
                        tool_mode: false,
                        lncheck: String::new(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs.clone(),
                            node_id,
                            batch_size: batch,
                        }),
                        work_dir: vo_model.specs_dir.clone(),
                        config_path: vo_model.config_path.clone(),
                        root_module: vo_model.root_module.clone(),
                        ..RunConfig::default()
                    };
                    let m = &vo_model;
                    let done = Arc::clone(&first_done);
                    handles.push(scope.spawn(move || {
                        let (inner, ctx) = make_eval_ctx(m);
                        let eval = RemoteDispatchBarrier {
                            inner,
                            first_x: 1,
                            second_x: 2,
                            first_done: done,
                        };
                        run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, opts)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("cluster node thread panicked"))
                    .collect()
            })
        };
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
            )),
            "VisitedOnlyClobber n={nodes} b={batch} expected Invariant(Inv), got {outs:?}"
        );
    }

    // 2. Hyp3Repro + ExitInPreExitInv_* (must exit cleanly) & TwoSuccViolFirst (must violate).
    std::fs::write(
        dir.join("Hyp3Repro.tla"),
        "\
---- MODULE Hyp3Repro ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Next == (x' = 2) \\/ (x' = 1)
Inv == IF x = 2 THEN TLCSet(\"exit\", TRUE) ELSE (x # 1)
====
",
    )
    .unwrap();
    let hyp3_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "Hyp3Repro".to_owned(),
        config_path: dir.join("Hyp3Repro.cfg"),
        spec: Arc::new(load_module_graph(&dir, "Hyp3Repro", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for (nodes, workers, batch) in [
        (1usize, 1usize, 256usize),
        (2, 1, 1),
        (2, 1, 256),
        (2, 2, 256),
        (3, 1, 1),
        (3, 2, 256),
    ] {
        for trial in 0..5 {
            let outs = run_real_cluster(&hyp3_model, nodes, workers, batch, false);
            assert!(
                outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
                "Hyp3Repro n={nodes} w={workers} b={batch} trial {trial} expected Success, got {outs:?}"
            );
        }
    }

    std::fs::write(
        dir.join("ExitInPreExitInvErr.tla"),
        "\
---- MODULE ExitInPreExitInvErr ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == (x = 0 /\\ x' = 2) \\/ (x = 0 /\\ x' = 99)
C == x < 99
Inv == IF x = 2 THEN (TLCSet(\"exit\", TRUE) /\\ FALSE) ELSE IF x = 99 THEN ((1 \\div 0) = 0) ELSE TRUE
====
",
    )
    .unwrap();
    let exit_err_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitInPreExitInvErr".to_owned(),
        config_path: dir.join("ExitInPreExitInvErr.cfg"),
        spec: Arc::new(load_module_graph(&dir, "ExitInPreExitInvErr", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C\nCHECK_DEADLOCK FALSE\n")
            .unwrap(),
    };
    for (nodes, batch) in [(1usize, 256usize), (2, 1), (2, 256), (3, 1)] {
        let outs = run_real_cluster(&exit_err_model, nodes, 1, batch, false);
        assert!(
            outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
            "ExitInPreExitInvErr n={nodes} b={batch} expected Success, got {outs:?}"
        );
    }

    std::fs::write(
        dir.join("ExitInPreExitInvAP.tla"),
        "\
---- MODULE ExitInPreExitInvAP ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == (x = 0 /\\ x' = 2) \\/ (x = 0 /\\ x' = 99)
Inv == IF x = 2 THEN (TLCSet(\"exit\", TRUE) /\\ FALSE) ELSE TRUE
AP == [][x' # 99]_x
====
",
    )
    .unwrap();
    let exit_ap_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitInPreExitInvAP".to_owned(),
        config_path: dir.join("ExitInPreExitInvAP.cfg"),
        spec: Arc::new(load_module_graph(&dir, "ExitInPreExitInvAP", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n")
            .unwrap(),
    };
    for (nodes, batch) in [(1usize, 256usize), (2, 1), (2, 256), (3, 1)] {
        let outs = run_real_cluster(&exit_ap_model, nodes, 1, batch, false);
        assert!(
            outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
            "ExitInPreExitInvAP n={nodes} b={batch} expected Success, got {outs:?}"
        );
    }

    // 3. MultiWorkerExitRace + deterministic PostExitRemoteDet (pre-exit remote unchecked state
    //    must not be dropped when peer calls RequestExit even with batch_delay=20ms).
    std::fs::write(
        dir.join("MultiWorkerExitRace.tla"),
        "\
---- MODULE MultiWorkerExitRace ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in 0..19
Next ==
    \\/ (x < 19 /\\ x' = 100)
    \\/ (x = 19 /\\ TLCSet(\"exit\", TRUE) /\\ x' = 200)
Inv == x # 100
====
",
    )
    .unwrap();
    let mwer_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "MultiWorkerExitRace".to_owned(),
        config_path: dir.join("MultiWorkerExitRace.cfg"),
        spec: Arc::new(load_module_graph(&dir, "MultiWorkerExitRace", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for (nodes, workers, batch) in [(2usize, 2usize, 1usize), (3, 1, 256), (3, 2, 256)] {
        let outs = run_real_cluster(&mwer_model, nodes, workers, batch, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
            )),
            "MultiWorkerExitRace n={nodes} w={workers} b={batch} expected Invariant(Inv), got {outs:?}"
        );
    }

    let init_a = find_int_owned_by(3, 0, 1, &[]);
    let init_b = find_int_owned_by(3, 2, 10, &[init_a]);
    let exit_st = find_int_owned_by(3, 2, 20, &[init_a, init_b]);
    let viol_remote = find_int_owned_by(3, 1, 100, &[]);
    std::fs::write(
        dir.join("PostExitRemoteDet.tla"),
        format!(
            "\
---- MODULE PostExitRemoteDet ----
EXTENDS Integers, TLC
VARIABLE x
Init == x \\in {{{init_a}, {init_b}}}
Next ==
    \\/ (x = {init_a} /\\ x' = {viol_remote})
    \\/ (x = {init_b} /\\ TLCSet(\"exit\", TRUE) /\\ x' = {exit_st})
Inv == x # {viol_remote}
====
"
        ),
    )
    .unwrap();
    let post_exit_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "PostExitRemoteDet".to_owned(),
        config_path: dir.join("PostExitRemoteDet.cfg"),
        spec: Arc::new(load_module_graph(&dir, "PostExitRemoteDet", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for workers in [1usize, 2usize] {
        let (listeners, addrs) = bind_ephemeral_listeners(3);
        let first_done = Arc::new((Mutex::new(false), Condvar::new()));
        let outs: Vec<CheckOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(3);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let cfg_run = RunConfig {
                    mode: RunMode::Check,
                    workers,
                    seed: 1,
                    fp_index: 0,
                    check_deadlock: false,
                    tool_mode: false,
                    lncheck: String::new(),
                    cluster: Some(ClusterConfig {
                        nodes: addrs.clone(),
                        node_id,
                        batch_size: 256,
                    }),
                    work_dir: post_exit_model.specs_dir.clone(),
                    config_path: post_exit_model.config_path.clone(),
                    root_module: post_exit_model.root_module.clone(),
                    ..RunConfig::default()
                };
                let m = &post_exit_model;
                let done = Arc::clone(&first_done);
                handles.push(scope.spawn(move || {
                    let (inner, ctx) = make_eval_ctx(m);
                    let eval = RemoteDispatchBarrier {
                        inner,
                        first_x: init_a,
                        second_x: init_b,
                        first_done: done,
                    };
                    run_cluster_with_listener(&eval, &ctx, &cfg_run, listener, delayed_opts)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("cluster node thread panicked"))
                .collect()
        });
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
            )),
            "PostExitRemoteDet w={workers} expected Invariant(Inv), got {outs:?}"
        );
    }

    // 4. Multi-worker (-workers 2) admit_local_state vs process_work_item race:
    //    Slow Inv(target) must still beat Deadlock(target) under workers=2.
    let n0_init = find_int_owned_by(2, 0, 1, &[]);
    let n1_init = find_int_owned_by(2, 1, 2, &[n0_init]);
    let dead_viol = find_int_owned_by(2, 1, 50, &[n0_init, n1_init]);
    std::fs::write(
        dir.join("Workers2InvVsDeadlock.tla"),
        format!(
            "\
---- MODULE Workers2InvVsDeadlock ----
EXTENDS Integers
VARIABLE x
Init == x \\in {{{n0_init}, {n1_init}}}
Next ==
    \\/ (x = {n0_init} /\\ x' = {dead_viol})
    \\/ (x = {n1_init} /\\ x' = {dead_viol})
Inv == x # {dead_viol}
====
"
        ),
    )
    .unwrap();
    let w2_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "Workers2InvVsDeadlock".to_owned(),
        config_path: dir.join("Workers2InvVsDeadlock.cfg"),
        spec: Arc::new(load_module_graph(&dir, "Workers2InvVsDeadlock", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK TRUE\n").unwrap(),
    };
    let (listeners_w2, addrs_w2) = bind_ephemeral_listeners(2);
    let outs_w2: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(2);
        for (node_id, listener) in listeners_w2.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 2,
                seed: 1,
                fp_index: 0,
                check_deadlock: true,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs_w2.clone(),
                    node_id,
                    batch_size: 1,
                }),
                work_dir: w2_model.specs_dir.clone(),
                config_path: w2_model.config_path.clone(),
                root_module: w2_model.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &w2_model;
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = SlowInvDeadlockWrapper {
                    inner,
                    watch_x: dead_viol,
                    pause_ms: 40,
                };
                run_cluster_with_listener(
                    &eval,
                    &ctx,
                    &cfg_run,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });
    assert!(
        outs_w2.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
        )),
        "Workers2InvVsDeadlock must report Invariant(Inv) before Deadlock, got {outs_w2:?}"
    );

    // 5. SingleTrInvAndAP (local & remote), FilteredTrAP, and ActionPropErrThenInv.
    let s0 = find_int_owned_by(2, 0, 0, &[]);
    let s1_local = find_int_owned_by(2, 0, 1, &[s0]);
    let s1_remote = find_int_owned_by(2, 1, 1, &[s0, s1_local]);
    for (case_name, target_x) in [("Local", s1_local), ("Remote", s1_remote)] {
        let mod_name = format!("SingleTrInvAndAP{case_name}");
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Integers
VARIABLE x
Init == x = {s0}
Next == x' = {target_x}
Inv == x = {s0}
AP == [][x' # {target_x}]_x
====
"
            ),
        )
        .unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.clone(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec: Arc::new(load_module_graph(&dir, &mod_name, &[]).unwrap()),
            cfg: parse_cfg(
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap(),
        };
        for nodes in [1usize, 2, 3] {
            let outs = run_real_cluster(&model, nodes, 1, 256, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "{mod_name} n={nodes} expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    std::fs::write(
        dir.join("FilteredTrAPPassInv.tla"),
        "\
---- MODULE FilteredTrAPPassInv ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
C == x = 0
Inv == x >= 0
AP == [][x' # 1]_x
====
",
    )
    .unwrap();
    let filt_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "FilteredTrAPPassInv".to_owned(),
        config_path: dir.join("FilteredTrAPPassInv.cfg"),
        spec: Arc::new(load_module_graph(&dir, "FilteredTrAPPassInv", &[]).unwrap()),
        cfg: parse_cfg(
            "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap(),
    };
    for nodes in [1usize, 2, 3] {
        let outs = run_real_cluster(&filt_model, nodes, 1, 256, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::ActionProperty { label, .. }, _) if label == "AP"
            )),
            "FilteredTrAPPassInv n={nodes} expected ActionProperty(AP), got {outs:?}"
        );
    }

    std::fs::write(
        dir.join("ActionPropErrThenInv.tla"),
        "\
---- MODULE ActionPropErrThenInv ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
Inv == x = 0
AP == [][(1 \\div 0) = 0]_x
====
",
    )
    .unwrap();
    let ap_err_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ActionPropErrThenInv".to_owned(),
        config_path: dir.join("ActionPropErrThenInv.cfg"),
        spec: Arc::new(load_module_graph(&dir, "ActionPropErrThenInv", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n")
            .unwrap(),
    };
    for nodes in [1usize, 2, 3] {
        let outs = run_real_cluster(&ap_err_model, nodes, 1, 256, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
            )),
            "ActionPropErrThenInv n={nodes} expected Invariant(Inv), got {outs:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_1_iter10_cluster_worker_exit_and_remote_ap_inv_order_parity() {
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct SlowInvWrapper {
        inner: HirEvaluator,
        watch_x: i64,
        pause_ms: u64,
    }
    impl SpecEvaluator for SlowInvWrapper {
        fn spec(&self) -> &CompiledSpec {
            self.inner.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            if self.inner.spec().op(op).name == "Inv"
                && state.first() == Some(&Value::Int(self.watch_x))
            {
                std::thread::sleep(Duration::from_millis(self.pause_ms));
            }
            self.inner
                .eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.inner.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.inner.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.inner.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.inner.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            self.inner.generate_next_with(ctx, next_op, state, sink)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.inner.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.inner.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    let dir = std::env::temp_dir().join(format!("eistla_cluster_m2_1_i10_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    // 1. ExitWorkerInvRequeue (literal + pinned remote owner with -workers 2 / -workers 4):
    //    Concurrent workers on the same node both calling TLCSet("exit", TRUE) /\ FALSE in Inv
    //    must suppress the violation and return Success across 100% of trials.
    std::fs::write(
        dir.join("ExitWorkerInvRequeue.tla"),
        "\
---- MODULE ExitWorkerInvRequeue ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == (x = 0 /\\ x' \\in {1, 2}) \\/ (x = 1 /\\ x' = 10) \\/ (x = 2 /\\ x' = 20)
Inv == IF x \\in {10, 20} THEN (TLCSet(\"exit\", TRUE) /\\ FALSE) ELSE TRUE
====
",
    )
    .unwrap();
    let exit_worker_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitWorkerInvRequeue".to_owned(),
        config_path: dir.join("ExitWorkerInvRequeue.cfg"),
        spec: Arc::new(load_module_graph(&dir, "ExitWorkerInvRequeue", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    assert!(matches!(
        run_single_node_reference(&exit_worker_model, false),
        CheckOutcome::Success(_)
    ));
    for (nodes, workers, batch, trials) in [
        (1usize, 2usize, 256usize, 5usize),
        (2, 2, 256, 10),
        (3, 2, 256, 15),
        (3, 4, 256, 10),
    ] {
        for trial in 0..trials {
            let outs = run_real_cluster(&exit_worker_model, nodes, workers, batch, false);
            assert!(
                outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
                "ExitWorkerInvRequeue n={nodes} w={workers} b={batch} trial {trial} expected Success, got {outs:?}"
            );
        }
    }

    let s0_pin = find_int_owned_by(3, 0, 0, &[]);
    let s1_pin = find_int_owned_by(3, 0, 1, &[s0_pin]);
    let s2_pin = find_int_owned_by(3, 2, 2, &[s0_pin, s1_pin]);
    let r10_pin = find_int_owned_by(3, 1, 10, &[s0_pin, s1_pin, s2_pin]);
    let r20_pin = find_int_owned_by(3, 1, 20, &[s0_pin, s1_pin, s2_pin, r10_pin]);
    std::fs::write(
        dir.join("ExitWorkerInvRequeuePinned.tla"),
        format!(
            "\
---- MODULE ExitWorkerInvRequeuePinned ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = {s0_pin}
Next ==
    \\/ (x = {s0_pin} /\\ x' \\in {{{s1_pin}, {s2_pin}}})
    \\/ (x = {s1_pin} /\\ x' = {r10_pin})
    \\/ (x = {s2_pin} /\\ x' = {r20_pin})
Inv == IF x \\in {{{r10_pin}, {r20_pin}}} THEN (TLCSet(\"exit\", TRUE) /\\ FALSE) ELSE TRUE
====
"
        ),
    )
    .unwrap();
    let exit_pinned_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "ExitWorkerInvRequeuePinned".to_owned(),
        config_path: dir.join("ExitWorkerInvRequeuePinned.cfg"),
        spec: Arc::new(load_module_graph(&dir, "ExitWorkerInvRequeuePinned", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for trial in 0..15 {
        let outs = run_real_cluster(&exit_pinned_model, 3, 2, 256, false);
        assert!(
            outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
            "ExitWorkerInvRequeuePinned trial {trial} expected Success, got {outs:?}"
        );
    }

    // TwoSuccViolFirst with -workers 2 must still report Invariant(Inv).
    std::fs::write(
        dir.join("TwoSuccViolFirstW2.tla"),
        "\
---- MODULE TwoSuccViolFirstW2 ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x' = x + 1
Inv == x < 2
====
",
    )
    .unwrap();
    let two_succ_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "TwoSuccViolFirstW2".to_owned(),
        config_path: dir.join("TwoSuccViolFirstW2.cfg"),
        spec: Arc::new(load_module_graph(&dir, "TwoSuccViolFirstW2", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n").unwrap(),
    };
    for nodes in [2usize, 3] {
        let outs = run_real_cluster(&two_succ_model, nodes, 2, 2, false);
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
            )),
            "TwoSuccViolFirstW2 n={nodes} expected Invariant(Inv), got {outs:?}"
        );
    }

    // 2. RemoteAPExitVsInv (H2b_RemoteAPExitVsInv_k2 / k3 + pinned remote owner):
    //    INVARIANT must evaluate before ACTION_PROPERTY on remote transitions.
    let init_ap = find_int_owned_by(2, 0, 0, &[2, 3]);
    let remote_n2 = find_int_owned_by(2, 1, 2, &[init_ap]);
    let remote_n3 = find_int_owned_by(3, 1, 3, &[init_ap]);
    for (tag, nodes, init_x, target) in [
        ("k2_lit", 2usize, 0i64, 2i64),
        ("k3_lit", 3usize, 0i64, 3i64),
        ("k2_pin", 2usize, init_ap, remote_n2),
        ("k3_pin", 3usize, init_ap, remote_n3),
    ] {
        let mod_name = format!("RemoteAPExitVsInv_{tag}");
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = {init_x}
Next == x' = {target}
Inv == x # {target}
AP == [][IF x' = {target} THEN (TLCSet(\"exit\", TRUE) /\\ FALSE) ELSE TRUE]_x
====
"
            ),
        )
        .unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.clone(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec: Arc::new(load_module_graph(&dir, &mod_name, &[]).unwrap()),
            cfg: parse_cfg(
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap(),
        };
        let ref_out = run_single_node_reference(&model, false);
        assert!(
            matches!(
                ref_out,
                CheckOutcome::Violated(Violation::Invariant { ref name, .. }, _) if name == "Inv"
            ),
            "{mod_name} single-node ref expected Invariant(Inv), got {ref_out:?}"
        );
        for (workers, batch) in [(1usize, 1usize), (1, 256), (2, 1)] {
            let outs = run_real_cluster(&model, nodes, workers, batch, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "{mod_name} n={nodes} w={workers} b={batch} expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    // 3. RemoteAPMutateRegVsInv (H3b_RemoteAPMutateReg_k2 / k3 + pinned remote owner):
    //    INVARIANT must see pre-AP register state, so AP fails with ActionProperty(AP).
    for (tag, nodes, init_x, target) in [
        ("k2_lit", 2usize, 0i64, 2i64),
        ("k3_lit", 3usize, 0i64, 3i64),
        ("k2_pin", 2usize, init_ap, remote_n2),
        ("k3_pin", 3usize, init_ap, remote_n3),
    ] {
        let mod_name = format!("RemoteAPMutateReg_{tag}");
        std::fs::write(
            dir.join(format!("{mod_name}.tla")),
            format!(
                "\
---- MODULE {mod_name} ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = {init_x} /\\ TLCSet(1, 0)
Next == x' = {target}
Inv == IF x = {target} THEN (TLCGet(1) = 0) ELSE TRUE
AP == [][IF x' = {target} THEN (TLCSet(1, 99) /\\ FALSE) ELSE TRUE]_x
====
"
            ),
        )
        .unwrap();
        let model = LoadedModel {
            specs_dir: dir.clone(),
            root_module: mod_name.clone(),
            config_path: dir.join(format!("{mod_name}.cfg")),
            spec: Arc::new(load_module_graph(&dir, &mod_name, &[]).unwrap()),
            cfg: parse_cfg(
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap(),
        };
        let ref_out = run_single_node_reference(&model, false);
        assert!(
            matches!(
                ref_out,
                CheckOutcome::Violated(Violation::ActionProperty { ref label, .. }, _)
                    if label == "AP"
            ),
            "{mod_name} single-node ref expected ActionProperty(AP), got {ref_out:?}"
        );
        for (workers, batch) in [(1usize, 1usize), (1, 256), (2, 1)] {
            let outs = run_real_cluster(&model, nodes, workers, batch, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::ActionProperty { label, .. }, _) if label == "AP"
                )),
                "{mod_name} n={nodes} w={workers} b={batch} expected ActionProperty(AP), got {outs:?}"
            );
        }
    }

    // 4. Local multi-worker wait_for_inv_checked before action_props:
    //    Worker B reaching the same local target state must wait for Worker A's Inv(target)
    //    before evaluating AP, so Inv wins over AP.
    let loc_a = find_int_owned_by(2, 0, 1, &[]);
    let loc_b = find_int_owned_by(2, 0, 2, &[loc_a]);
    let loc_target = find_int_owned_by(2, 0, 50, &[loc_a, loc_b]);
    std::fs::write(
        dir.join("LocalWaitInvBeforeAP.tla"),
        format!(
            "\
---- MODULE LocalWaitInvBeforeAP ----
EXTENDS Integers
VARIABLE x
Init == x \\in {{{loc_a}, {loc_b}}}
Next ==
    \\/ (x = {loc_a} /\\ x' = {loc_target})
    \\/ (x = {loc_b} /\\ x' = {loc_target})
Inv == x # {loc_target}
AP == [][x' # {loc_target}]_x
====
"
        ),
    )
    .unwrap();
    let local_wait_model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "LocalWaitInvBeforeAP".to_owned(),
        config_path: dir.join("LocalWaitInvBeforeAP.cfg"),
        spec: Arc::new(load_module_graph(&dir, "LocalWaitInvBeforeAP", &[]).unwrap()),
        cfg: parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n")
            .unwrap(),
    };
    let (listeners_lw, addrs_lw) = bind_ephemeral_listeners(2);
    let outs_lw: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(2);
        for (node_id, listener) in listeners_lw.into_iter().enumerate() {
            let cfg_run = RunConfig {
                mode: RunMode::Check,
                workers: 2,
                seed: 1,
                fp_index: 0,
                check_deadlock: false,
                tool_mode: false,
                lncheck: String::new(),
                cluster: Some(ClusterConfig {
                    nodes: addrs_lw.clone(),
                    node_id,
                    batch_size: 1,
                }),
                work_dir: local_wait_model.specs_dir.clone(),
                config_path: local_wait_model.config_path.clone(),
                root_module: local_wait_model.root_module.clone(),
                ..RunConfig::default()
            };
            let m = &local_wait_model;
            handles.push(scope.spawn(move || {
                let (inner, ctx) = make_eval_ctx(m);
                let eval = SlowInvWrapper {
                    inner,
                    watch_x: loc_target,
                    pause_ms: 40,
                };
                run_cluster_with_listener(
                    &eval,
                    &ctx,
                    &cfg_run,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    });
    assert!(
        outs_lw.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
        )),
        "LocalWaitInvBeforeAP expected Invariant(Inv), got {outs_lw:?}"
    );
}

#[test]
fn cluster_m2_2_1_collections_and_operators_match_single_node() {
    let spec_src = "\
---- MODULE M221ClusterSpec ----
EXTENDS Integers, SequencesExt, DyadicRationals, Bitwise, Folds, Quorum, HTML
BagsE == INSTANCE BagsExt
Gr == INSTANCE Graphs
UGr == INSTANCE UndirectedGraphs

VARIABLE step, bag, seq, dy, bitv, gconn

Init ==
    /\\ step = 0
    /\\ bag = (1 :> 1)
    /\\ seq = <<1>>
    /\\ dy = Zero
    /\\ bitv = 5
    /\\ gconn = Gr!AreConnectedIn(1, 2, Gr!EmptyGraph)

Next ==
    /\\ step < 3
    /\\ step' = step + 1
    /\\ bag' = BagsE!BagAdd(bag, step + 2)
    /\\ seq' = Snoc(step + 2, seq)
    /\\ dy' = Half(Add(dy, [num |-> 1, den |-> 1]))
    /\\ bitv' = Not(bitv) ^^ (step + 1)
    /\\ gconn' = UGr!AreConnectedIn(1, 2, [node |-> {1, 2}, edge |-> {{1, 2}}])

Inv ==
    /\\ IsDyadicRational(dy)
    /\\ BagsE!SumBag(bag) >= 1
    /\\ IsPrefix(<<1>>, seq)
    /\\ bitv >= 0
    /\\ IF step = 0 THEN ~gconn ELSE gconn
    /\\ SetToSeqs({\"a\", \"b\"}) = {<<\"a\", \"b\">>, <<\"b\", \"a\">>}
    /\\ SetToAllKPermutations({\"a\", \"b\"}) = {<<>>, <<\"a\">>, <<\"b\">>, <<\"a\", \"b\">>, <<\"b\", \"a\">>}
    /\\ BagsE!MapThenFoldBag(LAMBDA a, b : a \\o b, <<>>, LAMBDA e : <<e>>, LAMBDA S : CHOOSE x \\in S : \\A y \\in S : x <= y, (1 :> 2) @@ (2 :> 1)) = <<1, 1, 2>>
    /\\ Interleave(<<1, 3>>, <<2, 4>>) = <<<<1>>, <<2>>, <<3>>, <<4>>>>
    /\\ ~({} \\in QuorumSystem({1, 2}))
    /\\ HTMLJSLineElems(\"a\", \"b\") = \"document.getElementById(\\\"a\\\"), document.getElementById(\\\"b\\\")\"
====";
    let cfg_src = "\
INIT Init
NEXT Next
INVARIANT Inv
CONSTANT UnusedConst = 42
";
    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m221_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let spec_path = dir.join("M221ClusterSpec.tla");
    let cfg_path = dir.join("M221ClusterSpec.cfg");
    std::fs::write(&spec_path, spec_src).expect("write spec");
    std::fs::write(&cfg_path, cfg_src).expect("write cfg");

    let cfg = parse_cfg(cfg_src).expect("parse cfg");
    let spec =
        Arc::new(load_module_graph(&dir, "M221ClusterSpec", &[]).expect("load M221ClusterSpec"));
    let model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M221ClusterSpec".to_owned(),
        config_path: cfg_path,
        spec,
        cfg,
    };

    let single = run_single_node_reference(&model, false);
    let cluster_outs = run_real_cluster(&model, 3, 2, 8, false);
    let _ = std::fs::remove_dir_all(&dir);

    let single_distinct = match single {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected Success on single node, got {other:?}"),
    };
    assert_eq!(single_distinct, 4, "expected 4 distinct states (step=0..3)");
    assert_eq!(cluster_outs.len(), 3);
    for (i, out) in cluster_outs.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "cluster node {i} distinct_states mismatch"
            ),
            other => panic!("cluster node {i} failed: {other:?}"),
        }
    }
}

#[test]
fn m2_2_2_cluster_dynamic_atoms_and_trace() {
    let spec_src = "\
---- MODULE M222ClusterSpec ----
EXTENDS Integers, Sequences, TLC, TLCExt, Json, CBOR, GraphViz, Statistics

CONSTANT MV
VARIABLES step, dyn, hist

Init ==
    /\\ step = 0
    /\\ dyn = TLCModelValue(\"dyn_0\")
    /\\ hist = <<>>

Next ==
    /\\ step < 2
    /\\ step' = step + 1
    /\\ dyn' = TLCModelValue(\"dyn_\" \\o ToString(step + 1))
    /\\ hist' = Append(hist, TLCGet(\"action\").name)

Inv ==
    /\\ AssertEq(FromCBOR(ToCBOR(MV)), MV)
    /\\ AssertEq(FromCBOR(ToCBOR({dyn, MV})), {dyn, MV})
    /\\ AssertError(\"Attempted integer division by zero\", 1 \\div 0)
    /\\ AssertEq(Len(Trace), step + 1)
    /\\ ToJson([s |-> step, d |-> dyn]) # \"\"
    /\\ DotDiGraph([node |-> {1, 2}, edge |-> {<<1, 2>>}], LAMBDA n : ToString(n), LAMBDA e : \"e\") # \"\"
    /\\ ChiSquare(<<10, 10>>, <<10, 10>>, \"0.05\")
    /\\ TLCGetOrDefault(\"unset\", 5) = 5
====
";
    let cfg_src = "\
INIT Init
NEXT Next
INVARIANT Inv
CONSTANT MV = MV
";
    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m222_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let spec_path = dir.join("M222ClusterSpec.tla");
    let cfg_path = dir.join("M222ClusterSpec.cfg");
    std::fs::write(&spec_path, spec_src).expect("write spec");
    std::fs::write(&cfg_path, cfg_src).expect("write cfg");

    let cfg = parse_cfg(cfg_src).expect("parse cfg");
    let spec =
        Arc::new(load_module_graph(&dir, "M222ClusterSpec", &[]).expect("load M222ClusterSpec"));
    let model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M222ClusterSpec".to_owned(),
        config_path: cfg_path,
        spec,
        cfg,
    };

    let single = run_single_node_reference(&model, false);
    let cluster_outs = run_real_cluster(&model, 3, 2, 8, false);
    let _ = std::fs::remove_dir_all(&dir);

    let single_distinct = match single {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected Success on single node, got {other:?}"),
    };
    assert_eq!(single_distinct, 3, "expected 3 distinct states (step=0..2)");
    assert_eq!(cluster_outs.len(), 3);
    for (i, out) in cluster_outs.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "cluster node {i} distinct_states mismatch"
            ),
            other => panic!("cluster node {i} failed: {other:?}"),
        }
    }
}

#[test]
fn m2_2_2_r2_cluster_gt_64_dynamic_atoms_and_trace_in_init() {
    let spec_src = "\
---- MODULE M222ClusterGt64 ----
EXTENDS Integers, Sequences, FiniteSets, TLC, TLCExt

VARIABLES step, aset, nested, act_seen

Atoms70 == {TLCModelValue(\"a_\" \\o ToString(i)) : i \\in 1..70}

Init ==
    /\\ step = 0
    /\\ Len(Trace) = 1
    /\\ Trace[1].step = 0
    /\\ aset = {TLCModelValue(\"a_1\"), TLCModelValue(\"a_2\")}
    /\\ nested = {{TLCModelValue(\"a_1\"), TLCModelValue(\"a_2\")}, {1, 2}}
    /\\ act_seen = \"\"

StepLow ==
    /\\ step = 0
    /\\ step' = 1
    /\\ aset' = Atoms70
    /\\ nested' = {Atoms70, {TLCModelValue(\"a_1\"), TLCModelValue(\"a_2\")}}
    /\\ act_seen' = TLCGet(\"action\")'.name

StepHigh ==
    /\\ step = 1
    /\\ step' = 2
    /\\ aset' = {TLCModelValue(\"a_69\"), TLCModelValue(\"a_70\")}
    /\\ nested' = {aset', {1, 2}}
    /\\ act_seen' = TLCGet(\"action\")'.name

Next == StepLow \\/ StepHigh

Inv ==
    /\\ (step = 0 => (TLCGet(\"action\").name = \"Initial predicate\" /\\ Len(Trace) = 1))
    /\\ (step = 1 => (TLCGet(\"action\").name = \"StepLow\" /\\ act_seen = \"StepLow\" /\\ Cardinality(aset) = 70))
    /\\ (step = 2 => (TLCGet(\"action\").name = \"StepHigh\" /\\ act_seen = \"StepHigh\" /\\ Cardinality(aset) = 2))
====
";
    let cfg_src = "\
INIT Init
NEXT Next
INVARIANT Inv
CHECK_DEADLOCK FALSE
";
    let dir = std::env::temp_dir().join(format!(
        "eistla_cluster_m222_r2_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let spec_path = dir.join("M222ClusterGt64.tla");
    let cfg_path = dir.join("M222ClusterGt64.cfg");
    std::fs::write(&spec_path, spec_src).expect("write spec");
    std::fs::write(&cfg_path, cfg_src).expect("write cfg");

    let cfg = parse_cfg(cfg_src).expect("parse cfg");
    let spec = Arc::new(load_module_graph(&dir, "M222ClusterGt64", &[]).expect("load spec"));
    let model = LoadedModel {
        specs_dir: dir.clone(),
        root_module: "M222ClusterGt64".to_owned(),
        config_path: cfg_path,
        spec,
        cfg,
    };

    let single = run_single_node_reference(&model, false);
    let cluster_outs = run_real_cluster(&model, 3, 2, 8, false);
    let _ = std::fs::remove_dir_all(&dir);

    let single_distinct = match single {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected Success on single node, got {other:?}"),
    };
    assert_eq!(single_distinct, 3, "expected 3 distinct states (step=0..2)");
    assert_eq!(cluster_outs.len(), 3);
    for (i, out) in cluster_outs.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "cluster node {i} distinct_states mismatch"
            ),
            other => panic!("cluster node {i} failed: {other:?}"),
        }
    }
}

fn m4_2_scratch_dir(tag: &str) -> PathBuf {
    static NEXT_SCRATCH: AtomicUsize = AtomicUsize::new(1);
    let base = std::env::var_os("TEST_TMPDIR")
        .or_else(|| std::env::var_os("CARGO_TARGET_TMPDIR"))
        .map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test_tmp"),
            PathBuf::from,
        );
    let seq = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!("eistla_m4_2_{tag}_{}_{}", std::process::id(), seq));
    std::fs::create_dir_all(&dir).expect("create M4.2 scratch dir");
    dir
}

fn m4_2_load_inline_model(
    dir: &std::path::Path,
    module_name: &str,
    spec_src: &str,
    cfg_src: &str,
) -> LoadedModel {
    let spec_path = dir.join(format!("{module_name}.tla"));
    let cfg_path = dir.join(format!("{module_name}.cfg"));
    std::fs::write(&spec_path, spec_src).expect("write inline spec");
    std::fs::write(&cfg_path, cfg_src).expect("write inline cfg");
    let cfg = parse_cfg(cfg_src).expect("parse inline cfg");
    let spec = Arc::new(
        load_module_graph(dir, module_name, &[])
            .unwrap_or_else(|e| panic!("load {module_name}: {e}")),
    );
    LoadedModel {
        specs_dir: dir.to_path_buf(),
        root_module: module_name.to_owned(),
        config_path: cfg_path,
        spec,
        cfg,
    }
}

fn m4_2_run_cluster_with_cfg(
    model: &LoadedModel,
    nodes: usize,
    workers_per_node: usize,
    batch_size: usize,
    customize: impl Fn(&mut RunConfig, usize) + Send + Sync,
) -> Vec<CheckOutcome> {
    let (listeners, addrs) = bind_ephemeral_listeners(nodes);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(nodes);
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let mut cfg = RunConfig {
                mode: RunMode::Check,
                workers: workers_per_node,
                seed: 1,
                fp_index: 1,
                check_deadlock: false,
                tool_mode: false,
                lncheck: "default".to_owned(),
                cluster: Some(ClusterConfig {
                    nodes: addrs.clone(),
                    node_id,
                    batch_size,
                }),
                work_dir: model.specs_dir.clone(),
                config_path: model.config_path.clone(),
                root_module: model.root_module.clone(),
                ..RunConfig::default()
            };
            customize(&mut cfg, node_id);
            handles.push(scope.spawn(move || {
                let (eval, ctx) = make_eval_ctx(model);
                run_cluster_with_listener(&eval, &ctx, &cfg, listener, ClusterRunOptions::default())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    })
}

fn m4_2_run_single_with_cfg(
    model: &LoadedModel,
    customize: impl FnOnce(&mut RunConfig),
) -> CheckOutcome {
    let (eval, ctx) = make_eval_ctx(model);
    let mut cfg = RunConfig {
        mode: RunMode::Check,
        workers: 2,
        seed: 1,
        fp_index: 1,
        check_deadlock: false,
        tool_mode: false,
        lncheck: "default".to_owned(),
        cluster: None,
        work_dir: model.specs_dir.clone(),
        config_path: model.config_path.clone(),
        root_module: model.root_module.clone(),
        ..RunConfig::default()
    };
    customize(&mut cfg);
    run_bfs(&eval, &ctx, &cfg)
}

#[test]
#[allow(clippy::too_many_lines)]
fn m4_2_cluster_view_postcondition_tlcset_and_type_exit_parity() {
    let dir = m4_2_scratch_dir("view_post");

    // 1. VIEW + Symmetry + Liveness (concrete_dst) + mid-BFS TLCSet + POSTCONDITION + TLCGet("stats").behavior.actions
    let view_spec = "\
---- MODULE M42ViewPost ----
EXTENDS Integers, Sequences, TLC

CONSTANT Procs
VARIABLES p, aux, x

Sym == Permutations(Procs)
View == <<p, x>>

ASSUME TLCSet(1, 0)

Init ==
    /\\ p \\in Procs
    /\\ aux \\in {0, 1}
    /\\ x = 0

Inc ==
    /\\ x < 3
    /\\ p' = p
    /\\ aux' = 1 - aux
    /\\ x' = x + 1
    /\\ TLCSet(1, TLCGet(1) + 1)

Stay ==
    /\\ x = 3
    /\\ UNCHANGED <<p, aux, x>>

Next == Inc \\/ Stay
Spec == Init /\\ [][Next]_<<p, aux, x>> /\\ WF_<<p, aux, x>>(Inc)

EventuallyThree == <>(x = 3)
FailsEventuallyFour == <>(x = 4)

PostOk ==
    /\\ TLCGet(1) > 0
    /\\ \"Inc\" \\in DOMAIN TLCGet(\"stats\").behavior.actions
    /\\ TLCGet(\"stats\").behavior.actions[\"Inc\"] > 0

PostBad == TLCGet(1) < 0

BadTypeAct == x' = x + 1
====
";
    let ok_cfg = "\
SPECIFICATION Spec
CONSTANT Procs = {p1, p2}
SYMMETRY Sym
VIEW View
PROPERTY EventuallyThree
POSTCONDITION PostOk
";
    let ok_model = m4_2_load_inline_model(&dir, "M42ViewPost", view_spec, ok_cfg);
    let single_ok = m4_2_run_single_with_cfg(&ok_model, |_| {});
    let single_distinct = match single_ok {
        CheckOutcome::Success(ref s) => s.distinct_states,
        other => panic!("expected single-node Success for M42ViewPost ok, got {other:?}"),
    };
    // Symmetry collapses {p1,p2} into 1 orbit, VIEW projects <<p, x>> dropping aux -> 4 distinct states (x=0..3).
    assert_eq!(single_distinct, 4);
    let cluster_ok = m4_2_run_cluster_with_cfg(&ok_model, 2, 2, 4, |_, _| {});
    for (i, out) in cluster_ok.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "node {i} VIEW+Symmetry distinct_states mismatch"
            ),
            other => panic!("node {i} expected Success for M42ViewPost ok, got {other:?}"),
        }
    }

    // VIEW + failing liveness preserves concrete states on lasso trace & reports Temporal violation.
    let bad_live_cfg = "\
SPECIFICATION Spec
CONSTANT Procs = {p1, p2}
VIEW View
PROPERTY FailsEventuallyFour
";
    let bad_live_model = m4_2_load_inline_model(&dir, "M42ViewPost", view_spec, bad_live_cfg);
    let cluster_bad_live = m4_2_run_cluster_with_cfg(&bad_live_model, 2, 2, 4, |_, _| {});
    for (i, out) in cluster_bad_live.iter().enumerate() {
        match out {
            CheckOutcome::Violated(
                Violation::Temporal {
                    names,
                    trace,
                    loop_start,
                    ..
                },
                _,
            ) => {
                assert_eq!(names, &vec!["FailsEventuallyFour".to_owned()]);
                assert!(loop_start.is_some(), "node {i} expected lasso loop_start");
                assert!(!trace.is_empty(), "node {i} expected non-empty lasso trace");
            }
            other => panic!("node {i} expected Temporal violation under VIEW, got {other:?}"),
        }
    }

    // Failing POSTCONDITION returns Violation::Postcondition? No: Assertion/EvalFailure check!
    let bad_post_cfg = "\
SPECIFICATION Spec
CONSTANT Procs = {p1, p2}
VIEW View
POSTCONDITION PostBad
";
    let bad_post_model = m4_2_load_inline_model(&dir, "M42ViewPost", view_spec, bad_post_cfg);
    let single_bad_post = m4_2_run_single_with_cfg(&bad_post_model, |_| {});
    let cluster_bad_post = m4_2_run_cluster_with_cfg(&bad_post_model, 2, 2, 4, |_, _| {});
    assert!(matches!(single_bad_post, CheckOutcome::Violated(_, _)));
    for (i, out) in cluster_bad_post.iter().enumerate() {
        assert_eq!(
            std::mem::discriminant(out),
            std::mem::discriminant(&single_bad_post),
            "node {i} POSTCONDITION violation outcome mismatch: {out:?} vs {single_bad_post:?}"
        );
    }

    // Empty-init & assume-only POSTCONDITION still executes in coordinator post-quiescence barrier.
    let empty_spec = "\
---- MODULE M42EmptyInit ----
EXTENDS Integers
VARIABLE x
Init == x \\in {}
Next == x' = x
PostFalse == FALSE
====
";
    let empty_cfg = "\
INIT Init
NEXT Next
POSTCONDITION PostFalse
";
    let empty_model = m4_2_load_inline_model(&dir, "M42EmptyInit", empty_spec, empty_cfg);
    let cluster_empty = m4_2_run_cluster_with_cfg(&empty_model, 2, 1, 4, |_, _| {});
    for (i, out) in cluster_empty.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::EvalFailure { .. }, _)
            ),
            "node {i} empty-init POSTCONDITION=FALSE expected Violated(EvalFailure), got {out:?}"
        );
    }

    let assume_spec = "\
---- MODULE M42AssumeOnly ----
ASSUME TRUE
PostFalse == FALSE
====
";
    let assume_cfg = "POSTCONDITION PostFalse\n";
    let assume_model = m4_2_load_inline_model(&dir, "M42AssumeOnly", assume_spec, assume_cfg);
    let cluster_assume = m4_2_run_cluster_with_cfg(&assume_model, 2, 1, 4, |_, _| {});
    for (i, out) in cluster_assume.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::EvalFailure { .. }, _)
            ),
            "node {i} assume-only POSTCONDITION=FALSE expected Violated(EvalFailure), got {out:?}"
        );
    }

    // TYPE referencing action-level operator exits with ConfigError (CLI exit 151, not 76).
    let bad_type_cfg = "\
SPECIFICATION Spec
CONSTANT Procs = {p1}
TYPE BadTypeAct
";
    let bad_type_model = m4_2_load_inline_model(&dir, "M42ViewPost", view_spec, bad_type_cfg);
    let cluster_bad_type = m4_2_run_cluster_with_cfg(&bad_type_model, 2, 1, 4, |_, _| {});
    for (i, out) in cluster_bad_type.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::ConfigError(_)),
            "node {i} action-level TYPE expected ConfigError (151 parity), got {out:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn m4_2_cluster_liveness_simulate_continue_coverage_and_dump_parity() {
    let dir = m4_2_scratch_dir("live_sim");

    // 1. Infinite-state early-lasso liveness caught under `-lncheck default` without hanging.
    let inf_lasso_spec = "\
---- MODULE M42InfLasso ----
EXTENDS Integers
VARIABLES pc, x
Init == pc = 0 /\\ x = 0
Next ==
    \\/ (pc = 0 /\\ pc' = 1 /\\ x' = 0)
    \\/ (pc = 1 /\\ pc' = 1 /\\ x' = 0)
    \\/ (pc = 0 /\\ pc' = 2 /\\ x' = 1)
    \\/ (pc = 2 /\\ pc' = 2 /\\ x' = x + 1)
NeverNine == <>(pc = 9)
====
";
    let inf_lasso_cfg = "\
INIT Init
NEXT Next
PROPERTY NeverNine
";
    let inf_model = m4_2_load_inline_model(&dir, "M42InfLasso", inf_lasso_spec, inf_lasso_cfg);
    let cluster_inf = m4_2_run_cluster_with_cfg(&inf_model, 2, 2, 2, |cfg, _| {
        cfg.lncheck = "default".to_owned();
    });
    for (i, out) in cluster_inf.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::Violated(Violation::Temporal { .. }, _)),
            "node {i} infinite-state lasso with -lncheck default expected Temporal violation without hang, got {out:?}"
        );
    }

    // 2. Finite WF/SF fairness + -continue + -coverage + -dump (.txt & .dot) + Simulate.
    let full_spec = "\
---- MODULE M42FullModes ----
EXTENDS Integers, TLC
VARIABLES x, y
Init == x = 0 /\\ y \\in {0, 1}
StepA == x < 3 /\\ x' = x + 1 /\\ y' = y
StepB == x = 3 /\\ UNCHANGED <<x, y>>
Next == StepA \\/ StepB
SpecFair == Init /\\ [][Next]_<<x, y>> /\\ WF_<<x, y>>(StepA)
ReachThree == <>(x = 3)
InvNotTwo == x # 2
InvNotThree == x # 3
SimPost == TLCGet(\"stats\").traces >= 4
====
";
    let ok_cfg = "\
SPECIFICATION SpecFair
PROPERTY ReachThree
";
    let ok_model = m4_2_load_inline_model(&dir, "M42FullModes", full_spec, ok_cfg);
    let dump_txt = dir.join("cluster_dump.txt");
    let dump_dot = dir.join("cluster_dump.dot");
    let cluster_cov_txt = m4_2_run_cluster_with_cfg(&ok_model, 2, 2, 4, |cfg, _| {
        cfg.coverage_mins = Some(1);
        cfg.dump = Some(eistla_ir::DumpConfig {
            path: dump_txt.clone(),
            is_dot: false,
            action_labels: false,
            colorize: false,
            snapshot: false,
        });
    });
    match &cluster_cov_txt[0] {
        CheckOutcome::Success(s) => {
            assert_eq!(s.distinct_states, 8);
            let cov = s.coverage.as_ref().expect("node 0 expected coverage stats");
            assert!(
                cov.entries
                    .iter()
                    .any(|e| e.name.contains("StepA") && e.generated > 0),
                "expected non-zero StepA coverage entries, got {:?}",
                cov.entries
            );
        }
        other => panic!("node 0 expected Success with coverage, got {other:?}"),
    }
    assert!(dump_txt.exists(), "coordinator must write .txt dump file");
    let txt_body = std::fs::read_to_string(&dump_txt).expect("read dump txt");
    assert!(txt_body.contains("State "), "expected states in .txt dump");

    let cluster_dot = m4_2_run_cluster_with_cfg(&ok_model, 2, 1, 4, |cfg, _| {
        cfg.dump = Some(eistla_ir::DumpConfig {
            path: dump_dot.clone(),
            is_dot: true,
            action_labels: true,
            colorize: false,
            snapshot: false,
        });
    });
    assert!(matches!(&cluster_dot[0], CheckOutcome::Success(_)));
    let dot_body = std::fs::read_to_string(&dump_dot).expect("read dump dot");
    assert!(
        dot_body.contains("digraph") && dot_body.contains("->"),
        "expected transitions in .dot dump: {dot_body}"
    );

    // -continue collects multiple invariant violations across nodes.
    let cont_cfg = "\
SPECIFICATION SpecFair
INVARIANT InvNotTwo
INVARIANT InvNotThree
";
    let cont_model = m4_2_load_inline_model(&dir, "M42FullModes", full_spec, cont_cfg);
    let cluster_cont = m4_2_run_cluster_with_cfg(&cont_model, 2, 2, 4, |cfg, _| {
        cfg.continue_on_error = true;
    });
    for (i, out) in cluster_cont.iter().enumerate() {
        match out {
            CheckOutcome::CompletedWithViolations(viols, stats) => {
                assert_eq!(stats.distinct_states, 8);
                assert!(
                    viols.len() >= 2,
                    "node {i} expected >= 2 violations with -continue, got {viols:?}"
                );
            }
            other => panic!("node {i} expected CompletedWithViolations, got {other:?}"),
        }
    }

    // RunMode::Simulate across 2 nodes with trace file + POSTCONDITION + trace_liveness.
    let sim_cfg = "\
SPECIFICATION SpecFair
PROPERTY ReachThree
POSTCONDITION SimPost
";
    let sim_model = m4_2_load_inline_model(&dir, "M42FullModes", full_spec, sim_cfg);
    let sim_prefix = dir.join("sim_trace");
    let cluster_sim = m4_2_run_cluster_with_cfg(&sim_model, 2, 2, 4, |cfg, _| {
        cfg.mode = RunMode::Simulate {
            traces: 4,
            depth: 8,
        };
        cfg.simulate_file = Some(sim_prefix.clone());
    });
    for (i, out) in cluster_sim.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => {
                assert!(
                    s.states_checked >= 4,
                    "node {i} expected global simulated states_checked >= 4, got {s:?}"
                );
            }
            other => panic!("node {i} expected Simulate Success, got {other:?}"),
        }
    }
    let sim_files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read sim dir")
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("sim_trace_"))
        .collect();
    assert_eq!(
        sim_files.len(),
        4,
        "expected 4 disjoint simulate trace files across 2 nodes x 2 workers"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn m4_2_fast_cluster_engine_and_fallback_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct TestFastEvaluator {
        hir: HirEvaluator,
        init_calls: AtomicUsize,
        next_calls: AtomicUsize,
        inv_masked_calls: AtomicUsize,
        box_act_calls: AtomicUsize,
    }

    impl TestFastEvaluator {
        fn new(spec: Arc<CompiledSpec>) -> Self {
            Self {
                hir: HirEvaluator::new(spec),
                init_calls: AtomicUsize::new(0),
                next_calls: AtomicUsize::new(0),
                inv_masked_calls: AtomicUsize::new(0),
                box_act_calls: AtomicUsize::new(0),
            }
        }
    }

    impl SpecEvaluator for TestFastEvaluator {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for TestFastEvaluator {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            self.init_calls.fetch_add(1, Ordering::Relaxed);
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            self.next_calls.fetch_add(1, Ordering::Relaxed);
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_inv_masked_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            _conjunct_mask: u64,
        ) -> Option<EvalResult<AVal<'a>>> {
            self.inv_masked_calls.fetch_add(1, Ordering::Relaxed);
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            Some(
                self.hir
                    .eval_op(ctx.runtime(), op, &c, None, false, &[])
                    .and_then(|v| AVal::from_value(&v, ctx.shapes(), bump)),
            )
        }
        fn eval_box_action_compiled<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            _sub_idx: u16,
            cur: &[AVal<'a>],
            next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            let eistla_ir::OpBody::Expr(HirExpr::BoxAction { action, .. }) =
                &self.hir.spec().op(op).body
            else {
                return None;
            };
            self.box_act_calls.fetch_add(1, Ordering::Relaxed);
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Vec<Option<Value>> = next
                .iter()
                .map(|v| Some(v.to_value(ctx.shapes())))
                .collect();
            Some(
                self.hir
                    .eval_hir(ctx.runtime(), action, &c, Some(&n), false)
                    .and_then(|v| AVal::from_value(&v, ctx.shapes(), bump)),
            )
        }
    }

    let dir = m4_2_scratch_dir("fast_cluster");
    let spec_src = "\
---- MODULE M42FastCluster ----
EXTENDS Integers, Sequences, TLC
VARIABLES x, lbl
View == x
Init == x = 0 /\\ lbl = \"s0\"
Next == x < 3 /\\ x' = x + 1 /\\ lbl' = \"s\" \\o ToString(x + 1)
Inv == x >= 0 /\\ x <= 3
Mono == [][x' >= x]_<<x, lbl>>
Post == TLCGet(\"stats\").distinct = 4
SpecFair == Init /\\ [][Next]_<<x, lbl>> /\\ WF_<<x, lbl>>(Next)
Live == <>(x = 3)
====
";
    let fast_cfg = "\
INIT Init
NEXT Next
VIEW View
INVARIANT Inv
PROPERTY Mono
POSTCONDITION Post
";
    let fast_model = m4_2_load_inline_model(&dir, "M42FastCluster", spec_src, fast_cfg);
    let (listeners, addrs) = bind_ephemeral_listeners(2);
    let fast_evals: Vec<Arc<TestFastEvaluator>> = (0..2)
        .map(|_| Arc::new(TestFastEvaluator::new(Arc::clone(&fast_model.spec))))
        .collect();
    let fast_outs: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let addrs_c = addrs.clone();
            let model_c = fast_model.clone();
            let fe = Arc::clone(&fast_evals[node_id]);
            handles.push(scope.spawn(move || {
                let (_, ctx) = make_eval_ctx(&model_c);
                let cfg = RunConfig {
                    mode: RunMode::Check,
                    workers: 2,
                    seed: 1,
                    fp_index: 1,
                    check_deadlock: false,
                    lncheck: "default".to_owned(),
                    cluster: Some(ClusterConfig {
                        nodes: addrs_c,
                        node_id,
                        batch_size: 2,
                    }),
                    work_dir: model_c.specs_dir.clone(),
                    config_path: model_c.config_path.clone(),
                    root_module: model_c.root_module.clone(),
                    ..RunConfig::default()
                };
                run_fast_cluster_with_listener(
                    fe.as_ref(),
                    fe.as_ref(),
                    &ctx,
                    &cfg,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, out) in fast_outs.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, 4,
                "fast cluster node {i} expected 4 distinct states"
            ),
            other => panic!("fast cluster node {i} failed: {other:?}"),
        }
    }
    let total_init: usize = fast_evals
        .iter()
        .map(|e| e.init_calls.load(Ordering::Relaxed))
        .sum();
    let total_next: usize = fast_evals
        .iter()
        .map(|e| e.next_calls.load(Ordering::Relaxed))
        .sum();
    let total_inv_masked: usize = fast_evals
        .iter()
        .map(|e| e.inv_masked_calls.load(Ordering::Relaxed))
        .sum();
    let total_box_act: usize = fast_evals
        .iter()
        .map(|e| e.box_act_calls.load(Ordering::Relaxed))
        .sum();
    assert!(total_init > 0 && total_next > 0, "fast init/next must run");
    assert!(total_inv_masked > 0, "eval_inv_masked_fast must run");
    assert!(total_box_act > 0, "eval_box_action_compiled must run");

    // Fast cluster delegation modes: liveness and Simulate both succeed with identical totals.
    let live_cfg = "\
SPECIFICATION SpecFair
PROPERTY Live
";
    let live_model = m4_2_load_inline_model(&dir, "M42FastCluster", spec_src, live_cfg);
    let (listeners, addrs) = bind_ephemeral_listeners(2);
    let live_outs: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let addrs_c = addrs.clone();
            let model_c = live_model.clone();
            handles.push(scope.spawn(move || {
                let (_, ctx) = make_eval_ctx(&model_c);
                let fe = TestFastEvaluator::new(Arc::clone(&model_c.spec));
                let cfg = RunConfig {
                    mode: if node_id < 2 {
                        RunMode::Check
                    } else {
                        unreachable!()
                    },
                    workers: 1,
                    seed: 1,
                    fp_index: 1,
                    check_deadlock: false,
                    lncheck: "default".to_owned(),
                    cluster: Some(ClusterConfig {
                        nodes: addrs_c,
                        node_id,
                        batch_size: 4,
                    }),
                    work_dir: model_c.specs_dir.clone(),
                    config_path: model_c.config_path.clone(),
                    root_module: model_c.root_module.clone(),
                    ..RunConfig::default()
                };
                run_fast_cluster_with_listener(
                    &fe,
                    &fe,
                    &ctx,
                    &cfg,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, out) in live_outs.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::Success(s) if s.distinct_states == 4),
            "fast cluster liveness delegation node {i} expected Success(4), got {out:?}"
        );
    }

    let (listeners, addrs) = bind_ephemeral_listeners(2);
    let sim_outs: Vec<CheckOutcome> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let addrs_c = addrs.clone();
            let model_c = live_model.clone();
            handles.push(scope.spawn(move || {
                let (_, ctx) = make_eval_ctx(&model_c);
                let fe = TestFastEvaluator::new(Arc::clone(&model_c.spec));
                let cfg = RunConfig {
                    mode: RunMode::Simulate {
                        traces: 2,
                        depth: 6,
                    },
                    workers: 1,
                    seed: 1,
                    fp_index: 1,
                    check_deadlock: false,
                    lncheck: "default".to_owned(),
                    cluster: Some(ClusterConfig {
                        nodes: addrs_c,
                        node_id,
                        batch_size: 4,
                    }),
                    work_dir: model_c.specs_dir.clone(),
                    config_path: model_c.config_path.clone(),
                    root_module: model_c.root_module.clone(),
                    ..RunConfig::default()
                };
                run_fast_cluster_with_listener(
                    &fe,
                    &fe,
                    &ctx,
                    &cfg,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, out) in sim_outs.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::Success(s) if s.states_checked >= 2),
            "fast cluster simulate delegation node {i} expected Success, got {out:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn m4_2_iter2_remediation_regressions() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Iter2FastEval {
        hir: HirEvaluator,
    }

    impl Iter2FastEval {
        fn new(spec: Arc<CompiledSpec>) -> Self {
            Self {
                hir: HirEvaluator::new(spec),
            }
        }
    }

    impl SpecEvaluator for Iter2FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for Iter2FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel, nodes: usize, workers: usize| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(nodes);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nodes);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = Iter2FastEval::new(Arc::clone(&model_c.spec));
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("iter2_regressions");
    let _cleanup = Cleanup(dir.clone());

    // 1. LazySet/LazyFunc vs materialized Set/Func fingerprint parity in run_fast_cluster
    //    (both as state variables and via VIEW).
    let lazy_fp_spec = "\
---- MODULE Iter2LazyFp ----
EXTENDS Integers, Sequences
VARIABLES s, f
Init == s = {{}, {1}} /\\ f = <<1, 2>>
Next == s' = SUBSET {1} /\\ f' = [i \\in 1..2 |-> i]
ViewPair == <<s, f>>
====
";
    let lazy_fp_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let lazy_fp_view_cfg = "INIT Init\nNEXT Next\nVIEW ViewPair\nCHECK_DEADLOCK FALSE\n";

    let lazy_model = m4_2_load_inline_model(&dir, "Iter2LazyFp", lazy_fp_spec, lazy_fp_cfg);
    for nodes in [2usize, 3usize] {
        let outs = run_fast(&lazy_model, nodes, 2);
        for (i, out) in outs.iter().enumerate() {
            assert!(
                matches!(
                    out,
                    CheckOutcome::Success(st)
                        if st.states_generated == 2 && st.distinct_states == 1
                ),
                "LazyFp state var on {nodes} fast nodes (node {i}) expected (2 gen, 1 dist), got {out:?}"
            );
        }
    }

    let lazy_view_model =
        m4_2_load_inline_model(&dir, "Iter2LazyFp", lazy_fp_spec, lazy_fp_view_cfg);
    for nodes in [2usize, 3usize] {
        let outs = run_fast(&lazy_view_model, nodes, 2);
        for (i, out) in outs.iter().enumerate() {
            assert!(
                matches!(
                    out,
                    CheckOutcome::Success(st)
                        if st.states_generated == 2 && st.distinct_states == 1
                ),
                "LazyFp VIEW on {nodes} fast nodes (node {i}) expected (2 gen, 1 dist), got {out:?}"
            );
        }
    }

    // 2. POSTCONDITION inspecting TLCGet("stats").behavior.actions in run_fast_cluster.
    let post_actions_spec = "\
---- MODULE Iter2PostActions ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Inc == x < 5 /\\ x' = x + 1
Dec == x > 0 /\\ x' = x - 1
Next == Inc \\/ Dec
Post ==
    /\\ \"Inc\" \\in DOMAIN TLCGet(\"stats\").behavior.actions
    /\\ \"Dec\" \\in DOMAIN TLCGet(\"stats\").behavior.actions
    /\\ TLCGet(\"stats\").behavior.actions[\"Inc\"] = 5
    /\\ TLCGet(\"stats\").behavior.actions[\"Dec\"] = 5
====
";
    let post_actions_cfg = "INIT Init\nNEXT Next\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n";
    let post_model = m4_2_load_inline_model(
        &dir,
        "Iter2PostActions",
        post_actions_spec,
        post_actions_cfg,
    );
    for nodes in [2usize, 3usize] {
        let outs = run_fast(&post_model, nodes, 2);
        for (i, out) in outs.iter().enumerate() {
            assert!(
                matches!(
                    out,
                    CheckOutcome::Success(st)
                        if st.states_generated == 11 && st.distinct_states == 6
                ),
                "PostActions on {nodes} fast nodes (node {i}) expected Success(11, 6), got {out:?}"
            );
        }
    }

    // 3. Multi-hop mid-BFS TLCSet/TLCGet chain across 3-node HIR & AOT clusters (TlcSetBug).
    let tlc_set_spec = "\
---- MODULE Iter2TlcSetChain ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0 /\\ TLCSet(1, 10)
Next ==
    /\\ x < 30
    /\\ x' = x + 1
    /\\ IF x = 3 THEN TLCSet(2, TLCGet(1) + 5) ELSE TRUE
    /\\ IF x >= 6 THEN TLCSet(3, TLCGet(2) + x) ELSE TRUE
Post == TLCGet(2) = 15 /\\ TLCGet(3) = 44
====
";
    let tlc_set_cfg = "INIT Init\nNEXT Next\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n";
    let tlc_set_model = m4_2_load_inline_model(&dir, "Iter2TlcSetChain", tlc_set_spec, tlc_set_cfg);
    let hir_tlc_outs = m4_2_run_cluster_with_cfg(&tlc_set_model, 3, 2, 2, |_, _| {});
    for (i, out) in hir_tlc_outs.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::Success(st) if st.distinct_states == 31),
            "HIR 3-node TlcSetChain node {i} expected Success(31), got {out:?}"
        );
    }
    let fast_tlc_outs = run_fast(&tlc_set_model, 3, 2);
    for (i, out) in fast_tlc_outs.iter().enumerate() {
        assert!(
            matches!(out, CheckOutcome::Success(st) if st.distinct_states == 31),
            "Fast 3-node TlcSetChain node {i} expected Success(31), got {out:?}"
        );
    }

    // 4. HIR & Fast cluster Next evaluation error (uninitialized TLCGet(2)) exit 255 parity.
    let uninit_spec = "\
---- MODULE Iter2UninitTlcGet ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Next == x < 2 /\\ x' = TLCGet(2)
====
";
    let uninit_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let uninit_model = m4_2_load_inline_model(&dir, "Iter2UninitTlcGet", uninit_spec, uninit_cfg);
    let hir_uninit_outs = m4_2_run_cluster_with_cfg(&uninit_model, 3, 1, 2, |_, _| {});
    for (i, out) in hir_uninit_outs.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 255, .. }, _)
            ),
            "HIR 3-node UninitTlcGet node {i} expected EvalFailure exit 255, got {out:?}"
        );
    }
    let fast_uninit_outs = run_fast(&uninit_model, 3, 1);
    for (i, out) in fast_uninit_outs.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 255, .. }, _)
            ),
            "Fast 3-node UninitTlcGet node {i} expected EvalFailure exit 255, got {out:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn cluster_bug1_det_missed_2x2_workers_and_bug4_asym_init_sym_liveness() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Bug1FastEval {
        hir: HirEvaluator,
    }

    impl Bug1FastEval {
        fn new(spec: Arc<CompiledSpec>) -> Self {
            Self {
                hir: HirEvaluator::new(spec),
            }
        }
    }

    impl SpecEvaluator for Bug1FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for Bug1FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = m4_2_scratch_dir("bug1_bug4_cluster");
    let _cleanup = Cleanup(dir.clone());

    let det_src = "\
---- MODULE DetMissed2x2 ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x \\in {0, 1, 2, 3, 4}
Next ==
    \\/ (x \\in {0, 1, 2} /\\ x' = 100)
    \\/ (x \\in {3, 4} /\\ ((x' = 100) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = x + 200)))
Inv == x # 100
====
";
    let det_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let det_model = m4_2_load_inline_model(&dir, "DetMissed2x2", det_src, det_cfg);

    for batch in [1usize, 256] {
        for trial in 0..20 {
            let outs = run_real_cluster(&det_model, 2, 2, batch, false);
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "HIR DetMissed 2x2 trial {trial} batch={batch} expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    for batch in [1usize, 256] {
        for trial in 0..20 {
            let (listeners, addrs) = bind_ephemeral_listeners(2);
            let outs: Vec<CheckOutcome> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(2);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = det_model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx) = make_eval_ctx(&model_c);
                        let fe = Bug1FastEval::new(Arc::clone(&model_c.spec));
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 2,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            lncheck: "default".to_owned(),
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: batch,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::Invariant { name, .. }, _) if name == "Inv"
                )),
                "Fast DetMissed 2x2 trial {trial} batch={batch} expected Invariant(Inv), got {outs:?}"
            );
        }
    }

    // Bug 4: Asymmetric Init + SYMMETRY + liveness across 2-node cluster must not fabricate unreachable Init states.
    let asym_src = "\
---- MODULE AsymInitSymCluster ----
EXTENDS Naturals, TLC
CONSTANT a, b
VARIABLE x, y
Sym == Permutations({a, b})
Init == x = a /\\ y = 0
Next == x' = x /\\ y' = (IF y = 0 THEN 1 ELSE 0)
Spec == Init /\\ [][Next]_<<x, y>> /\\ WF_<<x, y>>(Next)
Prop == (y = 0) ~> (x = a /\\ y = 1)
====
";
    let asym_cfg = "\
SPECIFICATION Spec
CONSTANT a = a
CONSTANT b = b
SYMMETRY Sym
PROPERTY Prop
CHECK_DEADLOCK FALSE
";
    let asym_model = m4_2_load_inline_model(&dir, "AsymInitSymCluster", asym_src, asym_cfg);
    let asym_outs = run_real_cluster(&asym_model, 2, 2, 2, false);
    assert!(
        asym_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
        "AsymInitSymCluster expected Success(2 distinct) across 2 nodes, got {asym_outs:?}"
    );

    let sym_viol_src = "\
---- MODULE SymInitSymViolCluster ----
EXTENDS Naturals, TLC
CONSTANT a, b
VARIABLE x, y
Sym == Permutations({a, b})
Init == x \\in {a, b} /\\ y = 0
Next == x' = x /\\ y' = (IF y = 0 THEN 1 ELSE 0)
Spec == Init /\\ [][Next]_<<x, y>> /\\ WF_<<x, y>>(Next)
Prop == (y = 0) ~> (x = a /\\ y = 1)
====
";
    let sym_viol_model =
        m4_2_load_inline_model(&dir, "SymInitSymViolCluster", sym_viol_src, asym_cfg);
    let sym_viol_outs = run_real_cluster(&sym_viol_model, 2, 2, 2, false);
    assert!(
        sym_viol_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Violated(Violation::Temporal { .. }, _))),
        "SymInitSymViolCluster expected Temporal violation across 2 nodes, got {sym_viol_outs:?}"
    );
}

#[test]
fn f6_tier5_deep_liveness_chain_and_domain_key_comparability_cluster_parity() {
    let dir = m4_2_scratch_dir("f6_tier5");

    // 1. Deep 45,000-state finite liveness chain without tarjan_sccs stack overflow.
    let chain_src = "\
---- MODULE F6ClusterDeepLiveness ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 45000 /\\ x' = x + 1
Spec == Init /\\ [][Next]_x /\\ WF_x(Next)
Prop == <>(x = 45000)
====
";
    let chain_cfg = "\
SPECIFICATION Spec
PROPERTY Prop
CHECK_DEADLOCK FALSE
";
    let chain_model = m4_2_load_inline_model(&dir, "F6ClusterDeepLiveness", chain_src, chain_cfg);
    let chain_outs = run_real_cluster(&chain_model, 2, 2, 2, false);
    assert!(
        chain_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 45001)),
        "F6ClusterDeepLiveness expected Success(45001 distinct) across 2 nodes, got {chain_outs:?}"
    );

    // 2. Domain key comparability error (D1_BagAdd_NextErr) matches HIR/TLC Error outcome.
    let bag_src = "\
---- MODULE F6ClusterBagAddErr ----
EXTENDS Bags, BagsExt, Naturals
VARIABLE b
Init == b = SetToBag({1})
Next == b' = BagAdd(b, 2 :> 1)
====
";
    let bag_cfg = "\
INIT Init
NEXT Next
CHECK_DEADLOCK FALSE
";
    let bag_model = m4_2_load_inline_model(&dir, "F6ClusterBagAddErr", bag_src, bag_cfg);
    let bag_outs = run_real_cluster(&bag_model, 2, 2, 2, false);
    assert!(
        bag_outs.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
        )),
        "F6ClusterBagAddErr expected Violation::EvalFailure(75) outcome across 2 nodes, got {bag_outs:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter2_cluster_remediation_large_set_deep_chain_and_let_rec_parity() {
    use std::fmt::Write as _;
    let dir = m4_2_scratch_dir("f6_iter2");

    // 1. Gap 2: >16-element nested Tuple & SetOfSets mismatches -> EvalFailure(75) on 2 nodes.
    let large_tup_src = "\
---- MODULE F6ClusterLarge20Tuple ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == <<10, 2>> \\in ({<<j, 2>> : j \\in 0..19} \\cup {<<10, \"a\">>})
====
";
    let inv_cfg = "\
INIT Init
NEXT Next
INVARIANT Inv
CHECK_DEADLOCK FALSE
";
    let large_tup_model =
        m4_2_load_inline_model(&dir, "F6ClusterLarge20Tuple", large_tup_src, inv_cfg);
    let large_tup_outs = run_real_cluster(&large_tup_model, 2, 2, 2, false);
    assert!(
        large_tup_outs.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
        )),
        "F6ClusterLarge20Tuple expected Violation::EvalFailure(75), got {large_tup_outs:?}"
    );

    // 2. Gap 3a: 3000-operator chain succeeds without OS thread stack overflow.
    let mut chain_src =
        String::from("---- MODULE F6ClusterChain3000 ----\nEXTENDS Integers\nOp0 == 1\n");
    for i in 1..=3000 {
        let _ = writeln!(chain_src, "Op{i} == Op{}", i - 1);
    }
    chain_src.push_str("VARIABLE x\nInit == x = Op3000\nNext == UNCHANGED x\nInv == x = 1\n====\n");
    let chain_model = m4_2_load_inline_model(&dir, "F6ClusterChain3000", &chain_src, inv_cfg);
    let chain_outs = run_real_cluster(&chain_model, 2, 2, 2, false);
    assert!(
        chain_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 1)),
        "F6ClusterChain3000 expected Success(1 distinct), got {chain_outs:?}"
    );

    // 3. Gap 3b: Deep LET RECURSIVE exceeding MAX_RECURSION_DEPTH -> clean EvalFailure(75), no SIGABRT.
    //    Deep(50) succeeds across both debug (limit 256) and optimized (limit 2048) builds;
    //    Deep(500) cleanly completes or hits depth limit (never SIGABRTs);
    //    Deep(2500) cleanly hits MAX_RECURSION_DEPTH (75) across both builds without SIGABRT.
    let init_next_cfg = "\
INIT Init
NEXT Next
CHECK_DEADLOCK FALSE
";
    let shallow_src = "\
---- MODULE F6ClusterLetRec50 ----
EXTENDS Integers
VARIABLE x
Deep(n) == LET RECURSIVE R(_) R(k) == IF k = 0 THEN 0 ELSE R(k - 1) IN R(n)
Init == x = Deep(50)
Next == UNCHANGED x
====
";
    let shallow_model =
        m4_2_load_inline_model(&dir, "F6ClusterLetRec50", shallow_src, init_next_cfg);
    let shallow_outs = run_real_cluster(&shallow_model, 2, 2, 2, false);
    assert!(
        shallow_outs
            .iter()
            .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 1)),
        "F6ClusterLetRec50 expected Success(1 distinct), got {shallow_outs:?}"
    );

    let mid_src = "\
---- MODULE F6ClusterLetRec500 ----
EXTENDS Integers
VARIABLE x
Deep(n) == LET RECURSIVE R(_) R(k) == IF k = 0 THEN 0 ELSE R(k - 1) IN R(n)
Init == x = Deep(500)
Next == UNCHANGED x
====
";
    let mid_model = m4_2_load_inline_model(&dir, "F6ClusterLetRec500", mid_src, init_next_cfg);
    let mid_outs = run_real_cluster(&mid_model, 2, 2, 2, false);
    assert!(
        mid_outs.iter().all(|o| matches!(
            o,
            CheckOutcome::Success(s) if s.distinct_states == 1
        ) || matches!(
            o,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
        )),
        "F6ClusterLetRec500 expected clean Success or EvalFailure(75), got {mid_outs:?}"
    );

    let deep_src = "\
---- MODULE F6ClusterLetRec2500 ----
EXTENDS Integers
VARIABLE x
Deep(n) == LET RECURSIVE R(_) R(k) == IF k = 0 THEN 0 ELSE R(k - 1) IN R(n)
Init == x = Deep(2500)
Next == UNCHANGED x
====
";
    let deep_model = m4_2_load_inline_model(&dir, "F6ClusterLetRec2500", deep_src, init_next_cfg);
    let deep_outs = run_real_cluster(&deep_model, 2, 2, 2, false);
    assert!(
        deep_outs.iter().all(|o| matches!(
            o,
            CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
        )),
        "F6ClusterLetRec2500 expected Violation::EvalFailure(75), got {deep_outs:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter3_cluster_view_lazyset_and_subset_atom_and_cross_str() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct F6Iter3FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter3FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter3FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let run_fast = |model: &LoadedModel, nodes: usize, workers: usize| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(nodes);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nodes);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter3FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter3_cluster");
    let _cleanup = Cleanup(dir.clone());

    // Finding 1: VIEW + unenumerable LazySet state values ([a : Nat], SetPred on Nat, Nat, Diff).
    let view_lazy_src = "\
---- MODULE F6ClusterViewLazy ----
EXTENDS Integers
VARIABLES x, u, v, w, y
View == y
Init ==
    /\\ x = [a : Nat]
    /\\ u = {z \\in Nat : z < 2}
    /\\ v = Nat
    /\\ w = ([a : Nat] \\ {[a |-> 99]})
    /\\ y = 0
Next == y < 4 /\\ y' = y + 1 /\\ UNCHANGED <<x, u, v, w>>
Inv ==
    /\\ ([a |-> 5] \\in x)
    /\\ (1 \\in u)
    /\\ ~(2 \\in u)
    /\\ (3 \\in v)
    /\\ ([a |-> 5] \\in w)
    /\\ ~([a |-> 99] \\in w)
    /\\ (\"dyn_s\" \\in ({\"dyn_s\"} \\cup Nat))
====
";
    let view_lazy_cfg = "VIEW View\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let view_lazy_model =
        m4_2_load_inline_model(&dir, "F6ClusterViewLazy", view_lazy_src, view_lazy_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&view_lazy_model, 2, 2, 2, false)),
        ("FAST", run_fast(&view_lazy_model, 2, 2)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 5)),
            "F6ClusterViewLazy ({tag}) expected Success(5), got {outs:?}"
        );
    }

    // Finding 2: Atom \in SUBSET S fails with exit_code 75 across HIR & Fast cluster.
    let sub_mv_src = "\
---- MODULE F6ClusterSubMv ----
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \\in SUBSET {1})
====
";
    let mv_cfg = "CONSTANT mv = mv\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let sub_mv_model = m4_2_load_inline_model(&dir, "F6ClusterSubMv", sub_mv_src, mv_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&sub_mv_model, 2, 1, 2, false)),
        ("FAST", run_fast(&sub_mv_model, 2, 1)),
    ] {
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
            )),
            "F6ClusterSubMv ({tag}) expected EvalFailure(75), got {outs:?}"
        );
    }

    // Finding 3: Str in Cross & Cross/FuncSet/RecordSet \ {"a"} pass cleanly across HIR & Fast cluster.
    let cross_diff_src = "\
---- MODULE F6ClusterCrossDiff ----
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv ==
    /\\ ~(\"a\" \\in ({1} \\X {2}))
    /\\ ~(mv \\in (({1} \\X {2}) \\ {\"a\"}))
    /\\ ~(mv \\in (([{1} -> {2}]) \\ {\"a\"}))
    /\\ ~(mv \\in ([a : {1}] \\ {\"a\"}))
====
";
    let cross_diff_model =
        m4_2_load_inline_model(&dir, "F6ClusterCrossDiff", cross_diff_src, mv_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&cross_diff_model, 2, 1, 2, false)),
        ("FAST", run_fast(&cross_diff_model, 2, 1)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 1)),
            "F6ClusterCrossDiff ({tag}) expected Success(1), got {outs:?}"
        );
    }
}

#[allow(clippy::too_many_lines)]
#[test]
fn f6_iter4_cluster_union_error_prop_empty_subset_and_tokio_nested_guard() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter4FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter4FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter4FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter4FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter4_cluster");
    let _cleanup = Cleanup(dir.clone());

    // Finding 1: VIEW + Union(Nat, {"a"}) must fail with exit_code 75 across HIR & Fast cluster.
    let view_union_err_src = "\
---- MODULE F6Iter4ClusterViewUnionErr ----
EXTENDS Integers
VARIABLES x, y
View == y
Init == x = (Nat \\cup {\"a\"}) /\\ y = 0
Next == y < 2 /\\ y' = y + 1 /\\ UNCHANGED x
Inv == 5 \\in x /\\ \"a\" \\in x
====
";
    let view_cfg = "VIEW View\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let view_union_model = m4_2_load_inline_model(
        &dir,
        "F6Iter4ClusterViewUnionErr",
        view_union_err_src,
        view_cfg,
    );
    for (tag, outs) in [
        ("HIR", run_real_cluster(&view_union_model, 2, 1, 2, false)),
        ("FAST", run_fast(&view_union_model)),
    ] {
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
            )),
            "F6Iter4ClusterViewUnionErr ({tag}) expected EvalFailure(75), got {outs:?}"
        );
    }

    // Finding 1: LET S == {"a"} vs SUBSET {1} in Nat \cup S.
    let union_sub_src = "\
---- MODULE F6Iter4ClusterUnionSub ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == 5 \\in (SUBSET {1} \\cup Nat)
====
";
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let union_sub_model =
        m4_2_load_inline_model(&dir, "F6Iter4ClusterUnionSub", union_sub_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&union_sub_model, 2, 1, 2, false)),
        ("FAST", run_fast(&union_sub_model)),
    ] {
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
            )),
            "F6Iter4ClusterUnionSub ({tag}) expected EvalFailure(75), got {outs:?}"
        );
    }

    // Finding 2 & Iter 2b/3 positive parity: {} \in SUBSET 1, SUBSET {} \subseteq SUBSET 1, mv \in (SUBSET Nat \cup {mv}),
    // plus tokio-nested run_cluster_with_listener exercising InternTableGuard in node.rs:2049.
    let pass_src = "\
---- MODULE F6Iter4ClusterPass ----
EXTENDS Integers, Sequences
CONSTANT mv
VARIABLE x
Init == x = \"init_\" \\o \"0\"
Next == x = \"init_\" \\o \"0\" /\\ x' = \"next_\" \\o \"1\"
Inv ==
    /\\ ({} \\subseteq 1)
    /\\ ({} \\in SUBSET 1)
    /\\ (SUBSET {} \\subseteq SUBSET 1)
    /\\ (({} \\X {1}) \\subseteq 1)
    /\\ (mv \\in (SUBSET Nat \\cup {mv}))
====
";
    let mv_cfg = "CONSTANT mv = mv\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let pass_model = m4_2_load_inline_model(&dir, "F6Iter4ClusterPass", pass_src, mv_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&pass_model, 2, 1, 2, false)),
        ("FAST", run_fast(&pass_model)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "F6Iter4ClusterPass ({tag}) expected Success(2), got {outs:?}"
        );
    }

    // Invoke run_cluster_with_listener from inside an active tokio runtime to exercise node.rs:2049 InternTableGuard.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio rt");
    rt.block_on(async {
        let outs = run_real_cluster(&pass_model, 2, 1, 2, false);
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "tokio-nested run_cluster_with_listener expected Success(2), got {outs:?}"
        );
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter5_cluster_and_fast_findings1_to_4() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter5FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter5FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter5FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter5FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter5_cluster");
    let _cleanup = Cleanup(dir.clone());

    let pass_src = "\
---- MODULE F6Iter5ClusterPass ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = 1
Inv ==
    /\\ (({} \\X Nat) \\subseteq 1)
    /\\ ([b : {}, a : Nat] \\subseteq 1)
    /\\ ({y \\in (1..2000000) : y < 0} \\subseteq 1)
    /\\ ({y \\in SUBSET (1..20) : FALSE} \\in SUBSET 1)
    /\\ ((SUBSET (1..25) \\ SUBSET (1..25)) \\subseteq 1)
    /\\ (({} \\cap 1) = {})
    /\\ ((1 \\cap {}) = {})
    /\\ (({} \\ 1) = {})
    /\\ ((1 \\cap {y \\in (1..2000000) : FALSE}) = {})
    /\\ (\"\" \\in Seq({}))
    /\\ (\"ab\" \\in Seq({\"a\", \"b\"}))
    /\\ (Head(\"ab\") = \"a\")
    /\\ (Tail(\"ab\") = \"b\")
    /\\ (Append(\"ab\", \"c\") = \"abc\")
    /\\ (SelectSeq(\"aba\", LAMBDA c : c = \"a\") = <<\"a\", \"a\">>)
    /\\ (\"a\" \\in {<<\"a\">>})
    /\\ (\"ab\" \\in {<<a, b>> \\in ({\"a\"} \\X {\"b\"}) : a = \"a\"})
    /\\ (<<\"a\">> = \"a\")
    /\\ (LET f[<<a, b>> \\in ({\"a\"} \\X {\"b\"})] == a \\o b IN f[\"ab\"] = \"ab\")
====
";
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let pass_model = m4_2_load_inline_model(&dir, "F6Iter5ClusterPass", pass_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&pass_model, 2, 1, 2, false)),
        ("FAST", run_fast(&pass_model)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "F6Iter5ClusterPass ({tag}) expected Success(2), got {outs:?}"
        );
    }

    for (name, inv_expr) in [
        ("NatCrossEmpty", "(Nat \\X {}) \\subseteq 1"),
        ("RecNatEmpty", "[a : Nat, b : {}] \\subseteq 1"),
        ("RecBNatAEmpty", "[b : Nat, a : {}] \\subseteq 1"),
        ("NatFilterFalse", "{y \\in Nat : FALSE} \\subseteq 1"),
        ("Diff1Empty", "(1 \\ {}) = {}"),
        ("StrEqTup", "\"a\" = <<\"a\">>"),
        ("TupInStrSet", "<<1>> \\in {\"a\"}"),
        ("StrInSeqNat", "\"a\" \\in Seq(Nat)"),
    ] {
        let mod_name = format!("F6Iter5ClusterErr{name}");
        let src = format!(
            "\
---- MODULE {mod_name} ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv_expr}
====
"
        );
        let model = m4_2_load_inline_model(&dir, &mod_name, &src, base_cfg);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                )),
                "{mod_name} ({tag}) expected EvalFailure(75), got {outs:?}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter5b_cluster_and_fast_func_except_eq_and_diff_empty() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter5bFastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter5bFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter5bFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter5bFastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter5b_cluster");
    let _cleanup = Cleanup(dir.clone());

    let pass_src = "\
---- MODULE F6Iter5bClusterPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = 1
Inv ==
    /\\ ((SUBSET (1..25) \\ SUBSET (1..25)) = {})
    /\\ (SUBSET (SUBSET (1..25) \\ SUBSET (1..25)) = {{}})
    /\\ (Cardinality(SUBSET (1..25) \\ SUBSET (1..25)) = 0)
    /\\ ((SUBSET (1..26) \\ SUBSET (1..26)) = {})
    /\\ (Cardinality([1..25 -> {1, 2}] \\ [1..25 -> {1, 2}]) = 0)
    /\\ (LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] IN [f EXCEPT ![\"ab\"] = \"xy\"][\"ab\"] = \"xy\")
    /\\ (LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] IN [f EXCEPT ![\"ab\"] = @ \\o \"z\"][\"ab\"] = \"abz\")
    /\\ (LET f[<<a, b>> \\in (STRING \\X {\"b\"})] == a \\o b IN [f EXCEPT ![<<\"a\", \"b\">>] = \"xy\"][\"ab\"] = \"xy\")
    /\\ (LET f[a \\in STRING, b \\in {\"b\"}] == a \\o b IN [f EXCEPT ![\"a\", \"b\"] = \"xy\"][\"ab\"] = \"xy\")
    /\\ ([<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 1] = [s \\in {\"ab\"} |-> 1])
====
";
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let pass_model = m4_2_load_inline_model(&dir, "F6Iter5bClusterPass", pass_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&pass_model, 2, 1, 2, false)),
        ("FAST", run_fast(&pass_model)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "F6Iter5bClusterPass ({tag}) expected Success(2), got {outs:?}"
        );
    }

    for (name, inv_expr) in [
        (
            "FinFuncExStrNoop",
            "LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
        ),
        (
            "LazyExceptTupRead",
            "LET f[<<a, b>> \\in (STRING \\X {\"b\"})] == a \\o b g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
        ),
        (
            "FuncEqSymStrTup",
            "[s \\in {\"ab\"} |-> 1] = [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 1]",
        ),
        ("DiffSub26Sub25", "(SUBSET (1..26) \\ SUBSET (1..25)) = {}"),
    ] {
        let mod_name = format!("F6Iter5bClusterErr{name}");
        let src = format!(
            "\
---- MODULE {mod_name} ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv_expr}
====
"
        );
        let model = m4_2_load_inline_model(&dir, &mod_name, &src, base_cfg);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                )),
                "{mod_name} ({tag}) expected EvalFailure(75), got {outs:?}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter5c_cluster_and_fast_multi_key_mixed_str_seq_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter5cFastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter5cFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter5cFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .hir
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter5cFastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter5c_cluster_mixed_str_seq");
    let _cleanup = Cleanup(dir.clone());

    let pass_src = "\
---- MODULE F6Iter5cClusterPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = 1
f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b]
g == [f EXCEPT ![\"ab\"] = \"xy\"]
g2 == [f EXCEPT ![\"cb\"] = \"zw\"]
g3 == [f EXCEPT ![\"ab\"] = \"xy\", ![\"cb\"] = \"zw\"]
g4 == [g EXCEPT ![\"zz\"] = \"pq\"]
Inv ==
    /\\ (DOMAIN g = {\"ab\", <<\"c\", \"b\">>})
    /\\ (Cardinality(DOMAIN g) = 2)
    /\\ (\"ab\" \\in DOMAIN g)
    /\\ (<<\"a\", \"b\">> \\in DOMAIN g)
    /\\ (\"cb\" \\in DOMAIN g)
    /\\ (<<\"c\", \"b\">> \\in DOMAIN g)
    /\\ (g[\"ab\"] = \"xy\")
    /\\ (g[\"cb\"] = \"cb\")
    /\\ (DOMAIN g2 = {\"cb\", <<\"a\", \"b\">>})
    /\\ (DOMAIN g3 = {\"ab\", \"cb\"})
    /\\ (g3[\"ab\"] = \"xy\") /\\ (g3[\"cb\"] = \"zw\")
    /\\ (g4[\"ab\"] = \"xy\")
    /\\ ({\"ab\", <<\"c\", \"b\">>} = {\"ab\", <<\"c\", \"b\">>})
    /\\ (Cardinality({\"ab\", <<\"a\", \"b\">>}) = 1)
====
";
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let pass_model = m4_2_load_inline_model(&dir, "F6Iter5cClusterPass", pass_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&pass_model, 2, 1, 2, false)),
        ("FAST", run_fast(&pass_model)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "F6Iter5cClusterPass ({tag}) expected Success(2), got {outs:?}"
        );
    }

    for (name, inv_expr) in [
        (
            "Adv1ApplyCbTup",
            "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"c\", \"b\">>] = \"cb\"",
        ),
        (
            "Ex2ndApplyAbTup",
            "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"cb\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
        ),
        (
            "FuncSelfEq",
            "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g = g",
        ),
        (
            "SetTupStr",
            "{<<\"c\", \"b\">>, \"ab\"} = {<<\"c\", \"b\">>, \"ab\"}",
        ),
        (
            "MultiExceptStrThenTup",
            "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\", ![<<\"c\", \"b\">>] = \"zw\"] IN g[\"ab\"] = \"xy\"",
        ),
    ] {
        let mod_name = format!("F6Iter5cClusterErr{name}");
        let src = format!(
            "\
---- MODULE {mod_name} ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv_expr}
====
"
        );
        let model = m4_2_load_inline_model(&dir, &mod_name, &src, base_cfg);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                )),
                "{mod_name} ({tag}) expected EvalFailure(75), got {outs:?}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter6_cluster_and_fast_findings1_to_7() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter6FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter6FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter6FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter6FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter6_cluster_findings1_to_7");
    let _cleanup = Cleanup(dir.clone());
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    let pass_src = "\
---- MODULE F6Iter6ClusterPass ----
EXTENDS Integers, Sequences, FiniteSets, Bags, TLC
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = 1
Inv ==
    /\\ Cardinality({<<\"a\", \"b\">>} \\cup {\"ab\"}) = 1
    /\\ (\"a\" \\in {\"a\", 1})
    /\\ ({\"a\"} \\subseteq {\"a\", 1})
    /\\ (({\"a\"} \\cap {\"a\", 1}) = {\"a\"})
    /\\ (CHOOSE <<a, b>> \\in {\"ab\"} : a = \"a\") = \"ab\"
    /\\ ([<<a, b>> \\in {\"ab\"} |-> a \\o b][\"ab\"] = \"ab\")
    /\\ (\"ab\" \\in {<<a, b>> \\in ({\"a\"} \\X {\"b\"}) : a = \"a\"})
    /\\ (CopiesIn(\"ab\", SetToBag({\"ab\"}) (+) SetToBag({<<\"a\", \"b\">>})) = 2)
    /\\ BagIn(<<\"a\", \"b\">>, SetToBag({\"ab\"}))
    /\\ (SetToBag({<<\"a\", \"b\">>}) \\sqsubseteq SetToBag({\"ab\"}))
    /\\ LET f == [s \\in {\"ab\"} |-> 1] g == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 2] IN (f @@ g) = f
    /\\ LET f == [a \\in {\"a\"}, b \\in {\"b\"} |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[\"ab\"] = \"xy\"
====
";
    let pass_model = m4_2_load_inline_model(&dir, "F6Iter6ClusterPass", pass_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&pass_model, 2, 1, 2, false)),
        ("FAST", run_fast(&pass_model)),
    ] {
        assert!(
            outs.iter()
                .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 2)),
            "F6Iter6ClusterPass ({tag}) expected Success(2), got {outs:?}"
        );
    }

    for (name, inv_expr) in [
        (
            "UnionStrThenSeq",
            "Cardinality({\"ab\"} \\cup {<<\"a\", \"b\">>}) = 1",
        ),
        ("HeteroCard", "Cardinality({\"a\", 1}) = 2"),
        ("TupleForallStr", "\\A <<a, b>> \\in {\"ab\"} : a = \"a\""),
        (
            "BagsStrInTup",
            "BagIn(\"ab\", SetToBag({<<\"a\", \"b\">>}))",
        ),
        (
            "FuncCombineMixedDom",
            "LET f == [s \\in {\"ab\"} |-> 1] g == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> 2] IN Cardinality(DOMAIN (f @@ g)) = 2",
        ),
    ] {
        let mod_name = format!("F6Iter6ClusterErr{name}");
        let src = format!(
            "\
---- MODULE {mod_name} ----
EXTENDS Integers, Sequences, FiniteSets, Bags, TLC
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv_expr}
====
"
        );
        let model = m4_2_load_inline_model(&dir, &mod_name, &src, base_cfg);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                )),
                "{mod_name} ({tag}) expected EvalFailure(75), got {outs:?}"
            );
        }
    }

    // Finding 2: Action-level state FcnRcdValue EXCEPT !["ab"] fails with exit 75 in cluster too.
    let act_err_src = "\
---- MODULE F6Iter6ClusterStateExceptErr ----
EXTENDS Sequences
VARIABLE f
Init == f = [a \\in {\"a\"}, b \\in {\"b\"} |-> a \\o b]
Next == f' = [f EXCEPT ![\"ab\"] = f[\"ab\"] \\o \"z\"]
Inv == f[\"ab\"] \\in {\"ab\", \"abz\"}
====
";
    let act_model =
        m4_2_load_inline_model(&dir, "F6Iter6ClusterStateExceptErr", act_err_src, base_cfg);
    for (tag, outs) in [
        ("HIR", run_real_cluster(&act_model, 2, 1, 2, false)),
        ("FAST", run_fast(&act_model)),
    ] {
        assert!(
            outs.iter().all(|o| matches!(
                o,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
            )),
            "F6Iter6ClusterStateExceptErr ({tag}) expected EvalFailure(75), got {outs:?}"
        );
    }

    // Iter 6b: FcnLambdaValue vs constant-op caching and inverse (Str, Seq) parity in Cluster.
    for (name, src, expect_ok) in [
        (
            "F6Iter6bClusterInvErr",
            "\
---- MODULE F6Iter6bClusterInvErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
       IN h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1
====
",
            false,
        ),
        (
            "F6Iter6bClusterParamErr",
            "\
---- MODULE F6Iter6bClusterParamErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h(u) == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = u THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h(<<\"a\", \"b\">>)[\"ab\"] = 2
====
",
            false,
        ),
        (
            "F6Iter6bClusterStateDepErr",
            "\
---- MODULE F6Iter6bClusterStateDepErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN x + 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[\"ab\"] = 2
====
",
            false,
        ),
        (
            "F6Iter6bClusterModConstElseErr",
            "\
---- MODULE F6Iter6bClusterModConstElseErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[<<\"a\", \"b\">>] = 1
====
",
            false,
        ),
        (
            "F6Iter6bClusterFwRevApplyTupElsePass",
            "\
---- MODULE F6Iter6bClusterFwRevApplyTupElsePass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN h[<<\"a\", \"b\">>] = 1
====
",
            true,
        ),
        (
            "F6Iter6bClusterModConstPass",
            "\
---- MODULE F6Iter6bClusterModConstPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1
====
",
            true,
        ),
    ] {
        let model = m4_2_load_inline_model(&dir, name, src, base_cfg);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            if expect_ok {
                assert!(
                    outs.iter()
                        .all(|o| matches!(o, CheckOutcome::Success(s) if s.distinct_states == 1)),
                    "{name} ({tag}) expected Success(1), got {outs:?}"
                );
            } else {
                assert!(
                    outs.iter().all(|o| matches!(
                        o,
                        CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                    )),
                    "{name} ({tag}) expected EvalFailure(75), got {outs:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter7_findings_cluster_hir_and_fast_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter7FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter7FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter7FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter7FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter7_cluster");
    let _cleanup = Cleanup(dir.clone());
    let base_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    std::fs::write(
        dir.join("F6Iter7ClusterThmSub.tla"),
        "---- MODULE F6Iter7ClusterThmSub ----\nCONSTANT C\nTHEOREM T == [](C = 0)\n====\n",
    )
    .unwrap();

    for (name, src, cfg_text, expected_code) in [
        (
            "F6Iter7ClState1Then2",
            "\
---- MODULE F6Iter7ClState1Then2 ----
EXTENDS Integers, Sequences, FiniteSets
S == {\"ab\"}
VARIABLE x
Init == x = 1
Next == x = 1 /\\ x' = 2
Inv == IF x = 1 THEN (Cardinality(S) = 1) ELSE (<<\"a\", \"b\">> \\in S)
====
",
            base_cfg,
            0,
        ),
        (
            "F6Iter7ClNestedSet",
            "\
---- MODULE F6Iter7ClNestedSet ----
EXTENDS Sequences
T == {{\"ab\"}}
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == \\E s \\in T : <<\"a\", \"b\">> \\in s
====
",
            base_cfg,
            0,
        ),
        (
            "F6Iter7ClActFuncApp",
            "\
---- MODULE F6Iter7ClActFuncApp ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == LET S == {\"a\"} IN [k \\in (Nat \\cup S) |-> x' = k][5]
Inv == x >= 0
====
",
            base_cfg,
            75,
        ),
        (
            "F6Iter7ClPropBoxErr",
            "\
---- MODULE F6Iter7ClPropBoxErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
f == [i \\in {1} |-> 1]
Prop == [][f[99] = 1]_x
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            75,
        ),
        (
            "F6Iter7ClPropBoxDivZero",
            "\
---- MODULE F6Iter7ClPropBoxDivZero ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][1 \\div 0 = 1]_x
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            255,
        ),
        (
            "F6Iter7ClPropBoxNonBool42",
            "\
---- MODULE F6Iter7ClPropBoxNonBool42 ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][42]_x
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            75,
        ),
        (
            "F6Iter7ClPropBoxNonBool1",
            "\
---- MODULE F6Iter7ClPropBoxNonBool1 ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][1]_x
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            75,
        ),
        (
            "F6Iter7ClUseThmConst",
            "\
---- MODULE F6Iter7ClUseThmConst ----
VARIABLE x
Init == x = 0
Next == UNCHANGED x
I(k) == INSTANCE F6Iter7ClusterThmSub WITH C <- k
Prop == I(0)!T
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            75,
        ),
        (
            "F6Iter7ClPropDiamondErr",
            "\
---- MODULE F6Iter7ClPropDiamondErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
f == [i \\in {1} |-> 1]
Prop == <>(f[99] = 1)
====
",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            255,
        ),
        (
            "F6Iter7ClIsFiniteSetPredInf",
            "\
---- MODULE F6Iter7ClIsFiniteSetPredInf ----
EXTENDS Integers, FiniteSets
VARIABLE y
Init == y = 0
Next == UNCHANGED y
Inv == ~IsFiniteSet({x \\in Nat : x < 5})
====
",
            base_cfg,
            75,
        ),
        (
            "F6Iter7ClSetPredSub30False",
            "\
---- MODULE F6Iter7ClSetPredSub30False ----
EXTENDS Integers
VARIABLE y
Init == y = 0
Next == UNCHANGED y
Inv == ({x \\in SUBSET (1..30) : FALSE}) \\subseteq {1}
====
",
            base_cfg,
            0,
        ),
    ] {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, false)),
            ("FAST", run_fast(&model)),
        ] {
            if expected_code == 0 {
                assert!(
                    outs.iter().all(|o| matches!(o, CheckOutcome::Success(_))),
                    "{name} ({tag}) expected Success, got {outs:?}"
                );
            } else {
                assert!(
                    outs.iter().all(|o| matches!(
                        o,
                        CheckOutcome::Violated(Violation::EvalFailure { exit_code, .. }, _) if *exit_code == expected_code
                    )),
                    "{name} ({tag}) expected EvalFailure({expected_code}), got {outs:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn f6_iter8_findings_cluster_hir_and_fast_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter8FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter8FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter8FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let run_fast =
        |model: &LoadedModel, check_deadlock: bool, continue_on_error: bool| -> Vec<CheckOutcome> {
            let (listeners, addrs) = bind_ephemeral_listeners(2);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(2);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx) = make_eval_ctx(&model_c);
                        let fe = F6Iter8FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock,
                            continue_on_error,
                            lncheck: "default".to_owned(),
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };

    let dir = m4_2_scratch_dir("f6_iter8_cluster");
    let _cleanup = Cleanup(dir.clone());

    // Findings 1, 2, 3, and UNCHANGED type error across 2-node cluster HIR & FAST.
    for (name, src, cfg_text) in [
        (
            "ProbeACl",
            "\
---- MODULE ProbeACl ----
VARIABLE v
Init == v = [k \\in {1} |-> \"hello\"]
Next == v' = v /\\ (\\A b \\in DOMAIN v' : ((v'[b] = 1 /\\ v'[b] = 2) => TRUE))
====
",
            "INIT Init\nNEXT Next\n",
        ),
        (
            "ProbeECl",
            "\
---- MODULE ProbeECl ----
VARIABLE x, y
Init == x = 1 /\\ y = 1
Next == x' = \"a\" /\\ y' = 1 /\\ (<<x', y'>> = <<x, y>> \\/ TRUE)
====
",
            "INIT Init\nNEXT Next\n",
        ),
        (
            "ProbeA3Cl",
            "\
---- MODULE ProbeA3Cl ----
VARIABLE x
Init == x = \"hello\"
Next == x' = x
P == [][(x' = 1 /\\ x' = 2) => TRUE]_x
====
",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
        ),
        (
            "UnchTypeCl",
            "\
---- MODULE UnchTypeCl ----
VARIABLE x
Init == x = 1
Next == (x' = \"a\" /\\ UNCHANGED x) \\/ (x' = 1)
====
",
            "INIT Init\nNEXT Next\n",
        ),
    ] {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, true)),
            ("FAST", run_fast(&model, true, false)),
        ] {
            assert!(
                outs.iter().all(|o| matches!(
                    o,
                    CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
                )),
                "{name} ({tag}) expected EvalFailure(75), got {outs:?}"
            );
        }
    }

    // Finding 4: ProbeI3b (-continue) and ProbeI3 (-continue + deadlock) across 2-node cluster HIR & FAST.
    let i3b_src = "\
---- MODULE ProbeI3bCl ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2) \\/ (x = 2 /\\ x' = 2)
Inv == x < 2
Live == <>(x = 99)
====
";
    let i3_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n";
    let model_i3b = m4_2_load_inline_model(&dir, "ProbeI3bCl", i3b_src, i3_cfg);
    let outs_i3b_hir = m4_2_run_cluster_with_cfg(&model_i3b, 2, 1, 2, |cfg, _| {
        cfg.continue_on_error = true;
        cfg.check_deadlock = true;
    });
    let outs_i3b_fast = run_fast(&model_i3b, true, true);
    let (ev_i3b, ctx_i3b) = make_eval_ctx(&model_i3b);
    let rcfg_cont = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        continue_on_error: true,
        check_deadlock: true,
        ..RunConfig::default()
    };
    for (tag, outs) in [("HIR", outs_i3b_hir), ("FAST", outs_i3b_fast)] {
        for (nid, out) in outs.iter().enumerate() {
            match out {
                CheckOutcome::CompletedWithViolations(viols, stats) => {
                    assert_eq!(stats.states_generated, 4, "{tag} node {nid} gen");
                    assert_eq!(stats.distinct_states, 3, "{tag} node {nid} dist");
                    assert_eq!(stats.queue_left, 0, "{tag} node {nid} queue");
                    assert!(
                        viols.iter().any(
                            |v| matches!(v, Violation::Invariant { name, .. } if name == "Inv")
                        ),
                        "{tag} node {nid} missing Inv: {viols:?}"
                    );
                    assert!(
                        viols
                            .iter()
                            .any(|v| matches!(v, Violation::Temporal { .. })),
                        "{tag} node {nid} missing Temporal: {viols:?}"
                    );
                }
                other => panic!("{tag} node {nid} expected CompletedWithViolations, got {other:?}"),
            }
            let (rc, txt) = format_outcome_and_exit_code(out, &ev_i3b, &ctx_i3b, &rcfg_cont);
            assert_eq!(rc, 13, "{tag} node {nid} exit: {txt}");
            assert!(
                !txt.contains("Model checking completed. No error has been found."),
                "{tag} node {nid} printed false success: {txt}"
            );
        }
    }

    let i3_src = "\
---- MODULE ProbeI3Cl ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2)
Inv == x < 2
Live == <>(x = 99)
====
";
    let model_i3 = m4_2_load_inline_model(&dir, "ProbeI3Cl", i3_src, i3_cfg);
    let outs_i3_hir = m4_2_run_cluster_with_cfg(&model_i3, 2, 1, 2, |cfg, _| {
        cfg.continue_on_error = true;
        cfg.check_deadlock = true;
    });
    let outs_i3_fast = run_fast(&model_i3, true, true);
    let (ev_i3, ctx_i3) = make_eval_ctx(&model_i3);
    for (tag, outs) in [("HIR", outs_i3_hir), ("FAST", outs_i3_fast)] {
        for (nid, out) in outs.iter().enumerate() {
            assert!(
                matches!(
                    out,
                    CheckOutcome::ViolatedWithPrior(_, Violation::Deadlock { .. }, s)
                        if s.states_generated == 3 && s.distinct_states == 3 && s.queue_left == 0
                ),
                "{tag} node {nid} expected ViolatedWithPrior(Deadlock), got {out:?}"
            );
            let (rc, txt) = format_outcome_and_exit_code(out, &ev_i3, &ctx_i3, &rcfg_cont);
            assert_eq!(rc, 11, "{tag} node {nid} exit: {txt}");
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter8b_unch_box_liveness_cluster_hir_and_fast_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter8bFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter8bFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter8bFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(2);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter8bFastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: true,
                        continue_on_error: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter8b_cluster");
    let _cleanup = Cleanup(dir.clone());

    let cases: &[(&str, &str, &str, i32)] = &[
        (
            "UnchOpCl",
            "---- MODULE UnchOpCl ----\nVARIABLE x\nInit == x = 1\nOp == IF x = 1 THEN 1 ELSE \"a\"\nNext == x' = 2 /\\ UNCHANGED Op\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "UnchIfCl",
            "---- MODULE UnchIfCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = 2 /\\ UNCHANGED (IF x = 1 THEN 1 ELSE \"a\")\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "UnchFuncAppCl",
            "---- MODULE UnchFuncAppCl ----\nVARIABLE x, f\nInit == x = 1 /\\ f = [k \\in {1} |-> 1]\nNext == x' = 2 /\\ f' = [k \\in {1} |-> \"a\"] /\\ UNCHANGED f[1]\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "NegUnchCl",
            "---- MODULE NegUnchCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" /\\ ~(UNCHANGED x)\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "UnchPropCl",
            "---- MODULE UnchPropCl ----\nVARIABLE c, x, y\nInit == c = FALSE /\\ x = 1 /\\ y = \"a\"\nNext == c' = TRUE /\\ x' = 1 /\\ y' = \"a\"\nP == [][UNCHANGED (IF c THEN y ELSE x) \\/ TRUE]_<<c, x, y>>\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            75,
        ),
        (
            "StrSeqUnch1Cl",
            "---- MODULE StrSeqUnch1Cl ----\nVARIABLE x\nInit == x = \"ab\"\nNext == x' = <<\"a\", \"b\">> /\\ UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "StrSeqUnch2Cl",
            "---- MODULE StrSeqUnch2Cl ----\nVARIABLE x\nInit == x = <<\"a\", \"b\">>\nNext == x' = \"ab\" /\\ UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "BoxSubCl",
            "---- MODULE BoxSubCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == [][FALSE]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            75,
        ),
        (
            "BoxUnchCl",
            "---- MODULE BoxUnchCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == [][UNCHANGED x]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            75,
        ),
        (
            "BoxStrSeq1Cl",
            "---- MODULE BoxStrSeq1Cl ----\nVARIABLE x\nInit == x = \"ab\"\nNext == x' = <<\"a\", \"b\">>\nP == [][FALSE]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            75,
        ),
        (
            "BoxStrSeq2Cl",
            "---- MODULE BoxStrSeq2Cl ----\nVARIABLE x\nInit == x = <<\"a\", \"b\">>\nNext == x' = \"ab\"\nP == [][FALSE]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            0,
        ),
        (
            "BoxEvAngle1Cl",
            "---- MODULE BoxEvAngle1Cl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nP == []<><<FALSE>>_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            255,
        ),
        (
            "NegBoxEvAngleCl",
            "---- MODULE NegBoxEvAngleCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nP == ~([]<><<FALSE>>_x)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            255,
        ),
        (
            "EvBoxNotFalseCl",
            "---- MODULE EvBoxNotFalseCl ----\nVARIABLE x\nInit == x = 2\nNext == x' = \"b\"\nP == <>[][~FALSE]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            0,
        ),
        (
            "NotEvBoxNotFalseCl",
            "---- MODULE NotEvBoxNotFalseCl ----\nVARIABLE x\nInit == x = 2\nNext == x' = \"b\"\nP == ~(<>[][~FALSE]_x)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            13,
        ),
        (
            "EvBox1Cl",
            "---- MODULE EvBox1Cl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == <>[][TRUE]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY P\n",
            0,
        ),
        (
            "WFClean1Cl",
            "---- MODULE WFClean1Cl ----\nVARIABLE c, x\nInit == c = FALSE /\\ x = \"ab\"\nNext == c' = TRUE /\\ x' = <<\"a\", \"b\">>\nSpec == Init /\\ [][Next]_<<c, x>> /\\ WF_x(Next)\nP == <>(c = TRUE)\n====\n",
            "SPECIFICATION Spec\nPROPERTY P\n",
            255,
        ),
        (
            "WFClean2Cl",
            "---- MODULE WFClean2Cl ----\nVARIABLE c, x\nInit == c = FALSE /\\ x = <<\"a\", \"b\">>\nNext == c' = TRUE /\\ x' = \"ab\"\nSpec == Init /\\ [][Next]_<<c, x>> /\\ WF_x(Next)\nP == <>(c = TRUE)\n====\n",
            "SPECIFICATION Spec\nPROPERTY P\n",
            13,
        ),
    ];

    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: true,
        ..RunConfig::default()
    };
    for &(name, src, cfg_text, exp_rc) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 2, 1, 2, true)),
            ("FAST", run_fast(&model)),
        ] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter9_lncheck_or_short_circuit_and_wf_cluster_hir_and_fast_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter9FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter9FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter9FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let run_fast = |model: &LoadedModel| -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(3);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(3);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter9FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: true,
                        continue_on_error: false,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter9_cluster");
    let _cleanup = Cleanup(dir.clone());

    let cases: &[(&str, &str, &str, i32)] = &[
        (
            "InvDepth2VsLiveCl",
            "---- MODULE InvDepth2VsLiveCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2) \\/ (x = 2 /\\ x' = 2)\nInv == x < 2\nLive == <>(x = 99)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
            12,
        ),
        (
            "LnDefaultVsDeadlockCl",
            "---- MODULE LnDefaultVsDeadlockCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' = 1\nLive == <>(x = 99)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Live\n",
            11,
        ),
        (
            "BoxEvAngleLnDefaultCl",
            "---- MODULE BoxEvAngleLnDefaultCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == []<><<FALSE>>_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            255,
        ),
        (
            "SCTrueOrCl",
            "---- MODULE SCTrueOrCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (TRUE \\/ x = \"a\")\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "SCOrBothBoundCl",
            "---- MODULE SCOrBothBoundCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (TRUE \\/ x' = \"a\")\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "SCOrInInitCl",
            "---- MODULE SCOrInInitCl ----\nVARIABLE x\nInit == x = 1 /\\ (TRUE \\/ x = \"a\")\nNext == x' = 1\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "SCOrNestedLetCl",
            "---- MODULE SCOrNestedLetCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (LET P == TRUE IN P \\/ x = \"a\")\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "SCOrTwoVarsBoundCl",
            "---- MODULE SCOrTwoVarsBoundCl ----\nVARIABLE x, y\nInit == x = 1 /\\ y = 1\nNext == x' = 1 /\\ (TRUE \\/ x = \"a\") /\\ y' = 1\n====\n",
            "INIT Init\nNEXT Next\n",
            75,
        ),
        (
            "SCExistsIfBadCl",
            "---- MODULE SCExistsIfBadCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (\\E y \\in {1, 2} : IF y = 1 THEN TRUE ELSE x = \"a\")\n====\n",
            "INIT Init\nNEXT Next\n",
            0,
        ),
        (
            "WFFalsePlainCl",
            "---- MODULE WFFalsePlainCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(FALSE)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WFFalseCl",
            "---- MODULE WFFalseCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(<<FALSE>>_x)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WFFalseAndPrimeCl",
            "---- MODULE WFFalseAndPrimeCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(FALSE /\\ x' = 2)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WFPrimeAndFalseCl",
            "---- MODULE WFPrimeAndFalseCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x' = 2 /\\ FALSE)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WfOneEqTwoCl",
            "---- MODULE WfOneEqTwoCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(1 = 2)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WFVarEqSelfCl",
            "---- MODULE WFVarEqSelfCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x' = x)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            0,
        ),
        (
            "WFCondFalseCl",
            "---- MODULE WFCondFalseCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x = 2 /\\ x' = 3)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            255,
        ),
        (
            "SFFalsePlainCl",
            "---- MODULE SFFalsePlainCl ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == SF_x(FALSE)\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
            255,
        ),
    ];

    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: true,
        ..RunConfig::default()
    };
    for &(name, src, cfg_text, exp_rc) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        for (tag, outs) in [
            ("HIR", run_real_cluster(&model, 3, 1, 2, true)),
            ("FAST", run_fast(&model)),
        ] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter10_cluster_lncheck_continue_slow_dump_and_empty_func() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, DumpConfig, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter10FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter10FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter10FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let run_hir_cfg = |model: &LoadedModel,
                       continue_on_error: bool,
                       dump: Option<DumpConfig>|
     -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(3);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(3);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                let dump_c = dump.clone();
                handles.push(scope.spawn(move || {
                    let (ev, ctx) = make_eval_ctx(&model_c);
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: true,
                        continue_on_error,
                        dump: dump_c,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_cluster_with_listener(
                        &ev,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let run_fast_cfg = |model: &LoadedModel,
                        continue_on_error: bool,
                        dump: Option<DumpConfig>|
     -> Vec<CheckOutcome> {
        let (listeners, addrs) = bind_ephemeral_listeners(3);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(3);
            for (node_id, listener) in listeners.into_iter().enumerate() {
                let addrs_c = addrs.clone();
                let model_c = model.clone();
                let dump_c = dump.clone();
                handles.push(scope.spawn(move || {
                    let (_, ctx) = make_eval_ctx(&model_c);
                    let fe = F6Iter10FastEval {
                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                    };
                    let cfg = RunConfig {
                        mode: RunMode::Check,
                        workers: 1,
                        seed: 1,
                        fp_index: 1,
                        check_deadlock: true,
                        continue_on_error,
                        dump: dump_c,
                        lncheck: "default".to_owned(),
                        cluster: Some(ClusterConfig {
                            nodes: addrs_c,
                            node_id,
                            batch_size: 2,
                        }),
                        work_dir: model_c.specs_dir.clone(),
                        config_path: model_c.config_path.clone(),
                        root_module: model_c.root_module.clone(),
                        ..RunConfig::default()
                    };
                    run_fast_cluster_with_listener(
                        &fe,
                        &fe,
                        &ctx,
                        &cfg,
                        listener,
                        ClusterRunOptions::default(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let dir = m4_2_scratch_dir("f6_iter10_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: true,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, bool, i32)] = &[
        (
            "ContinueInfLnDefaultCl",
            "---- MODULE ContinueInfLnDefaultCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\nInv == x < 3\nLive == <>(x = -1)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
            true,
            13,
        ),
        (
            "SlowLn256Cl",
            "---- MODULE SlowLn256Cl ----\nEXTENDS Integers, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 300 /\\ Cardinality({i \\in 1..5000 : i > 0}) = 5000 /\\ x' = x + 1\nInv == x < 280\nLive == <>(x = 999)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
            false,
            12,
        ),
        (
            "ExcEmptyFuncStateCl",
            "---- MODULE ExcEmptyFuncStateCl ----\nVARIABLE f\nInit == f = [y \\in {} |-> 0]\nNext == f' = [f EXCEPT ![\"a\"] = 1, !.b = 2, ![1] = 3]\n====\n",
            "INIT Init\nNEXT Next\n",
            false,
            0,
        ),
        (
            "ExcEmptyFuncSetCl",
            "---- MODULE ExcEmptyFuncSetCl ----\nVARIABLE f\nInit == f \\in [{} -> {1}]\nNext == f' = [f EXCEPT ![\"a\"] = 2]\n====\n",
            "INIT Init\nNEXT Next\n",
            false,
            0,
        ),
        (
            "ExcEmptySeqStrCl",
            "---- MODULE ExcEmptySeqStrCl ----\nVARIABLE x\nInit == x = [<<>> EXCEPT ![\"a\"] = 1]\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\n",
            false,
            75,
        ),
    ];

    for &(name, src, cfg_text, cont, exp_rc) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        for (tag, outs) in [
            ("HIR", run_hir_cfg(&model, cont, None)),
            ("FAST", run_fast_cfg(&model, cont, None)),
        ] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
            }
        }
    }

    // Finding 4: -dump and -dump dot write dump files on violation and -continue + deadlock.
    let dump_inv_model = m4_2_load_inline_model(
        &dir,
        "DumpInvCl",
        "---- MODULE DumpInvCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < 3 /\\ x' = x + 1\nInv == x < 2\n====\n",
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    let cont_dead_model = m4_2_load_inline_model(
        &dir,
        "ContDeadInvCl",
        "---- MODULE ContDeadInvCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ x' = x + 1\nInv == x < 1\n====\n",
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    let (ev_di, ctx_di) = make_eval_ctx(&dump_inv_model);
    let (ev_cd, ctx_cd) = make_eval_ctx(&cont_dead_model);

    for (tag, is_fast) in [("HIR", false), ("FAST", true)] {
        let dump_path = dir.join(format!("dump_inv_{tag}.dump"));
        let dot_path = dir.join(format!("dump_inv_{tag}.dot"));
        let cd_path = dir.join(format!("cont_dead_{tag}.dump"));
        let _ = std::fs::remove_file(&dump_path);
        let _ = std::fs::remove_file(&dot_path);
        let _ = std::fs::remove_file(&cd_path);

        let d_cfg = DumpConfig {
            path: dump_path.clone(),
            is_dot: false,
            action_labels: false,
            colorize: false,
            snapshot: false,
        };
        let outs_d = if is_fast {
            run_fast_cfg(&dump_inv_model, false, Some(d_cfg))
        } else {
            run_hir_cfg(&dump_inv_model, false, Some(d_cfg))
        };
        for (nid, out) in outs_d.iter().enumerate() {
            let (rc, txt) = format_outcome_and_exit_code(out, &ev_di, &ctx_di, &rcfg_def);
            assert_eq!(rc, 12, "DumpInvCl ({tag}) node {nid} got {rc}: {txt}");
        }
        let d_body = std::fs::read_to_string(&dump_path).expect("DumpInv dump file must exist");
        assert!(
            d_body.contains("x = 0") && d_body.contains("x = 1"),
            "DumpInv ({tag}) dump missing states: {d_body}"
        );

        let dot_cfg = DumpConfig {
            path: dot_path.clone(),
            is_dot: true,
            action_labels: false,
            colorize: false,
            snapshot: false,
        };
        let outs_dot = if is_fast {
            run_fast_cfg(&dump_inv_model, false, Some(dot_cfg))
        } else {
            run_hir_cfg(&dump_inv_model, false, Some(dot_cfg))
        };
        for (nid, out) in outs_dot.iter().enumerate() {
            let (rc, txt) = format_outcome_and_exit_code(out, &ev_di, &ctx_di, &rcfg_def);
            assert_eq!(rc, 12, "DumpInvCl dot ({tag}) node {nid} got {rc}: {txt}");
        }
        let dot_body = std::fs::read_to_string(&dot_path).expect("DumpInv dot file must exist");
        assert!(
            dot_body.contains("digraph") && dot_body.contains("x = 0"),
            "DumpInv ({tag}) dot invalid: {dot_body}"
        );

        let cd_cfg = DumpConfig {
            path: cd_path.clone(),
            is_dot: false,
            action_labels: false,
            colorize: false,
            snapshot: false,
        };
        let outs_cont_dead = if is_fast {
            run_fast_cfg(&cont_dead_model, true, Some(cd_cfg))
        } else {
            run_hir_cfg(&cont_dead_model, true, Some(cd_cfg))
        };
        for (nid, out) in outs_cont_dead.iter().enumerate() {
            let (rc, txt) = format_outcome_and_exit_code(out, &ev_cd, &ctx_cd, &rcfg_def);
            assert_eq!(rc, 11, "ContDeadInvCl ({tag}) node {nid} got {rc}: {txt}");
        }
        let cd_body = std::fs::read_to_string(&cd_path).expect("ContDeadInv dump file must exist");
        assert!(
            cd_body.contains("x = 0") && cd_body.contains("x = 1") && cd_body.contains("x = 2"),
            "ContDeadInv ({tag}) dump missing states: {cd_body}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter11_cluster_hardening_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter11FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter11FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter11FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter11_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "ClusterSetPredUnnormViewCl",
            "---- MODULE ClusterSetPredUnnormViewCl ----\nEXTENDS Naturals\nVARIABLES x, y\nInit == \\E S \\in {{\"a\", 1}} : x = {n \\in Nat : n > 0 /\\ \"a\" \\in S} /\\ y = 0\nNext == y < 8 /\\ x' = x /\\ y' = y + 1\nView == y\nInv == 1 \\in x\n====\n",
            "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(9),
        ),
        (
            "ArgMaxRealsInNextCl",
            "---- MODULE ArgMaxRealsInNextCl ----\nEXTENDS Reals\nVARIABLE x\nInit == x = 0\nNext == x' = CHOOSE a \\in {1 / 2, 1 / 3} : \\A b \\in {1 / 2, 1 / 3} : b <= a\nInv == x \\in {0, 1 / 2}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "ArgMaxInfinityInNextCl",
            "---- MODULE ArgMaxInfinityInNextCl ----\nEXTENDS Reals\nVARIABLE x\nInit == x = 0\nNext == x' = CHOOSE a \\in {1, Infinity} : \\A b \\in {1, Infinity} : b <= a\nInv == x \\in {0, Infinity}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "FuncWithoutEmptyStateVarCl",
            "---- MODULE FuncWithoutEmptyStateVarCl ----\nEXTENDS Integers\nVARIABLE f\nInit == f = <<>>\nNext == f' = [[k \\in DOMAIN f \\ {\"a\"} |-> f[k]] EXCEPT ![\"b\"] = 2]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(1),
        ),
        (
            "StrSetEqEmptyFuncFwdCl",
            "---- MODULE StrSetEqEmptyFuncFwdCl ----\nVARIABLE x\nInit == x = ({[y \\in {} |-> 0]} = {\"\"})\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "StrSetEqEmptyFuncRevCl",
            "---- MODULE StrSetEqEmptyFuncRevCl ----\nVARIABLE x\nInit == x = ({\"\"} = {[y \\in {} |-> 0]})\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
    ];

    for &(name, src, cfg_text, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter11FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter12_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter12FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter12FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter12FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter12_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "RecStr1Cl",
            "---- MODULE RecStr1Cl ----\nEXTENDS Naturals, Sequences\nRECURSIVE Rep(_, _)\nRep(s, n) == IF n = 0 THEN \"\" ELSE s \\o Rep(s, n - 1)\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == Rep(\"a\", x + 1) = IF x = 0 THEN \"a\" ELSE \"aa\"\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "RecStr2Cl",
            "---- MODULE RecStr2Cl ----\nEXTENDS Naturals, Sequences\nRECURSIVE Rep2(_)\nRep2(n) == \"b\" \\o (IF n = 0 THEN \"\" ELSE Rep2(n - 1))\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == Rep2(x) = IF x = 0 THEN \"b\" ELSE \"bb\"\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "RecMixStrSeqCl",
            "---- MODULE RecMixStrSeqCl ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix(_)\nRepMix(n) == IF n = 0 THEN <<1>> ELSE \"a\" \\o RepMix(n - 1)\nVARIABLE x\nInit == x = RepMix(1)\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "RecMixEmptyStrSeqCl",
            "---- MODULE RecMixEmptyStrSeqCl ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix4(_)\nRepMix4(n) == IF n = 0 THEN <<1>> ELSE \"\" \\o RepMix4(n - 1)\nVARIABLE x\nInit == x = RepMix4(1)\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "RecMixEmptySeqStrCl",
            "---- MODULE RecMixEmptySeqStrCl ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix3(_)\nRepMix3(n) == IF n = 0 THEN \"a\" ELSE <<>> \\o RepMix3(n - 1)\nVARIABLE x\nInit == x = RepMix3(1)\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
    ];

    for &(name, src, cfg_text, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter12FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }

    // ExternRealsRoot: root module extends Naturals + extern ExtReal (which exports Half=1/2, Inf=Infinity).
    let ext_tla_path = dir.join("RootNoRealCl.tla");
    let ext_cfg_path = dir.join("RootNoRealCl.cfg");
    std::fs::write(
        &ext_tla_path,
        "---- MODULE RootNoRealCl ----\nEXTENDS Naturals, ExtRealCl\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nInv == (x = 0) \\/ (Half < 1 /\\ 1 < Inf /\\ Half + Half = 1)\n====\n",
    )
    .unwrap();
    std::fs::write(&ext_cfg_path, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let ext_spec = Arc::new(
        load_module_graph(&dir, "RootNoRealCl", &["ExtRealCl"])
            .expect("load RootNoRealCl with extern ExtRealCl"),
    );
    let ext_cfg = parse_cfg(&std::fs::read_to_string(&ext_cfg_path).unwrap()).unwrap();
    let ext_bindings: Vec<(eistla_ir::ExternId, Value)> = ext_spec.extern_modules[0]
        .symbols
        .iter()
        .map(|(eid, _, sym)| {
            let val = match sym.as_str() {
                "Half" => Value::Real(1, 2),
                "Inf" => Value::Infinity(false),
                other => panic!("unexpected extern symbol {other}"),
            };
            (*eid, val)
        })
        .collect();
    let ext_ev = HirEvaluator::new(Arc::clone(&ext_spec));
    let ext_ctx = RuntimeContext::new(
        Arc::clone(&ext_spec),
        ext_cfg.clone(),
        ext_bindings.clone(),
        1,
    )
    .unwrap();
    let (listeners, addrs) = bind_ephemeral_listeners(3);
    let ext_outs = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(3);
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let addrs_c = addrs.clone();
            let spec_c = Arc::clone(&ext_spec);
            let cfg_c = ext_cfg.clone();
            let bind_c = ext_bindings.clone();
            let dir_c = dir.clone();
            let cpath_c = ext_cfg_path.clone();
            handles.push(scope.spawn(move || {
                let ctx_n = RuntimeContext::new(Arc::clone(&spec_c), cfg_c, bind_c, 1).unwrap();
                let fe = F6Iter12FastEval {
                    hir: HirEvaluator::new(spec_c),
                };
                let cfg = RunConfig {
                    mode: RunMode::Check,
                    workers: 1,
                    seed: 1,
                    fp_index: 1,
                    check_deadlock: false,
                    cluster: Some(ClusterConfig {
                        nodes: addrs_c,
                        node_id,
                        batch_size: 2,
                    }),
                    work_dir: dir_c,
                    config_path: cpath_c,
                    root_module: "RootNoRealCl".to_owned(),
                    ..RunConfig::default()
                };
                run_fast_cluster_with_listener(
                    &fe,
                    &fe,
                    &ctx_n,
                    &cfg,
                    listener,
                    ClusterRunOptions::default(),
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (nid, out) in ext_outs.iter().enumerate() {
        let (rc, txt) = format_outcome_and_exit_code(out, &ext_ev, &ext_ctx, &rcfg_def);
        assert_eq!(rc, 0, "ExternRealsRoot cluster node {nid} failed: {txt}");
        assert!(
            matches!(out, CheckOutcome::Success(s) if s.distinct_states == 2),
            "ExternRealsRoot cluster node {nid} expected distinct_states=2, got {out:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter13_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter13FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter13FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter13FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter13_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "SurrClu",
            "---- MODULE SurrClu ----\nEXTENDS Naturals, Sequences\nVARIABLE s, n\nInit == s = \"\" /\\ n = 0\nNext ==\n  /\\ n < 6\n  /\\ n' = n + 1\n  /\\ s' = IF n = 0 THEN Head(\"😀\") ELSE Tail(\"😀\")\nInv == (n = 0) \\/ (n > 0 /\\ s \\o s = IF n = 1 THEN Head(\"😀\") \\o Head(\"😀\") ELSE Tail(\"😀\") \\o Tail(\"😀\"))\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(7),
        ),
        (
            "RecordSurrCl",
            "---- MODULE RecordSurrCl ----\nEXTENDS Naturals, Sequences\nVARIABLE r, n\nInit == r = [k \\in {\"a\"} |-> 0] /\\ n = 0\nNext ==\n  /\\ n < 4\n  /\\ n' = n + 1\n  /\\ r' = [k \\in {Head(\"😀\")} |-> n + 1]\nInv == (n = 0) \\/ (n > 0 /\\ r[Head(\"😀\")] = n)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(5),
        ),
        (
            "BigDomFuncStateCl",
            "---- MODULE BigDomFuncStateCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in DOMAIN F |-> x + 1]\n  IN G[{}] = x + 1 /\\ G[{1}] = x + 1\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "BigWithDomFuncStateCl",
            "---- MODULE BigWithDomFuncStateCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in (DOMAIN F) \\cup {{99}} |-> IF s \\in DOMAIN F THEN F[s] ELSE 77 + x]\n      d == DOMAIN G\n  IN G[{1}] = x /\\ G[{99}] = 77 + x /\\ ({99} \\in d)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "BoxPrimeRandomSubsetCl",
            "---- MODULE BoxPrimeRandomSubsetCl ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == [][RandomSubset(-1, {1})' = {}]_x\n====\n",
            "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "NextRandomSubsetNegCl",
            "---- MODULE NextRandomSubsetNegCl ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = {}\nNext == x' = RandomSubset(-1, {1})\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
    ];

    for &(name, src, cfg_text, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter13FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter14_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter14FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter14FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter14FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter14_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "FuncSetSubSingCl",
            "---- MODULE FuncSetSubSingCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == SUBSET (1..25)\n      F == [s \\in D |-> x]\n      G == [f \\in [D -> {1}] |-> 1]\n  IN /\\ F \\in [D -> {x}]\n     /\\ ~(F \\in [D -> {x + 1}])\n     /\\ G[[s \\in D |-> 1]] = 1\n     /\\ G = G\n     /\\ [D -> {1}] = {[s \\in D |-> 1]}\n     /\\ [D -> {1}] \\subseteq {[s \\in D |-> 1]}\n     /\\ Cardinality([D -> {1}]) = 1\n     /\\ Cardinality([D -> {}]) = 0\n     /\\ ~(F \\in [D -> {}])\n     /\\ [D -> {}] = {}\n     /\\ [f \\in [D -> {}] |-> 1] = <<>>\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "BigRangeSingCl",
            "---- MODULE BigRangeSingCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == 1..5000000\n      F == [s \\in D |-> 1]\n      G == [f \\in [D -> {1}] |-> 1]\n  IN F \\in [D -> {1}] /\\ G[F] = 1 /\\ G = G /\\ [D -> {}] = {}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "SetPredSub26FalseCl",
            "---- MODULE SetPredSub26FalseCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  /\\ {s \\in SUBSET (1..26) : FALSE} = {}\n  /\\ {y \\in (SUBSET (1..25)) \\cap {{}, {99}} : y = {}} = {{}}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "NatEmptyRejectCl",
            "---- MODULE NatEmptyRejectCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [Nat -> {}] = {}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "NonSingRejectCl",
            "---- MODULE NonSingRejectCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [SUBSET (1..25) -> {1, 2}] = {}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
    ];

    for &(name, src, cfg_text, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter14FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter15_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter15FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter15FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter15FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val =
                self.hir
                    .eval_op(ctx.runtime(), op_id, &c, n.as_deref(), in_prime, &a_vals)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter15_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "FuncSetSetPredDomCodCl",
            "---- MODULE FuncSetSetPredDomCodCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {n \\in 1..5000000 : n = 1}\n      C == {n \\in 1..5000000 : n <= 2}\n      S == {f \\in [D -> C] : f[1] = 1}\n  IN /\\ Cardinality([D -> {1, 2}]) = 2\n     /\\ Cardinality([D -> C]) = 2\n     /\\ S = {[s \\in {1} |-> 1]}\n     /\\ SUBSET D = {{}, {1}}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "FuncSetSetPredTooBigCl",
            "---- MODULE FuncSetSetPredTooBigCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [{n \\in 1..5000000 : TRUE} -> {1, 2}] = {}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "MultiBinderBigRangeCl",
            "---- MODULE MultiBinderBigRangeCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [a \\in 1..5000000, b \\in {1} |-> 1]\n      G == [a \\in 1..5000000, <<b, c>> \\in {<<1, 2>>} |-> x + 1]\n      H == [<<a, b>> \\in (1..5000000) \\X {1} |-> 1]\n  IN /\\ F \\in [DOMAIN F -> {1}]\n     /\\ G \\in [DOMAIN G -> {x + 1}]\n     /\\ H \\in [DOMAIN H -> {1}]\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "MixedArityTupleFuncErrCl",
            "---- MODULE MixedArityTupleFuncErrCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv ==\n  LET F == [<<a, b>> \\in {1, <<1, 2>>} |-> 1]\n  IN F \\in [DOMAIN F -> {1}]\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "SetPredUnionEmptyCrossCl",
            "---- MODULE SetPredUnionEmptyCrossCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET S1 == {s \\in (1..5000000) \\cup ({} \\X Nat) : s = 1}\n      S2 == {s \\in ({} \\X Nat) \\cup (1..3) : s = 1}\n  IN /\\ S1 = {1}\n     /\\ S2 = {1}\n     /\\ S1 = S2\n     /\\ Cardinality(({} \\X Nat) \\cup (1..3)) = 3\n     /\\ ({} \\X Nat) = {}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "EmptyCrossFuncSetErrCl",
            "---- MODULE EmptyCrossFuncSetErrCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([s \\in 1..5000000 |-> 1] \\in [1..5000000 -> ({} \\X Nat)])\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
        (
            "TupleInEmptyCrossBigCl",
            "---- MODULE TupleInEmptyCrossBigCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == ~([s \\in 1..5000000 |-> <<1, 2>>] \\in [1..5000000 -> ({} \\X Nat)])\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "FuncEqSetPredExceptCl",
            "---- MODULE FuncEqSetPredExceptCl ----\nEXTENDS Naturals, FiniteSets, TLC\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {n \\in 1..5000000 : n = 1}\n      F1 == [[n \\in D |-> 1] EXCEPT ![1] = 2]\n      F2 == [n \\in D |-> 2]\n  IN /\\ F1 = F2\n     /\\ {F1} = {F2}\n     /\\ Cardinality({F1, F2}) = 1\n     /\\ F1 = (1 :> 2)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "FuncEqStateDedupCl",
            "---- MODULE FuncEqStateDedupCl ----\nEXTENDS Naturals, TLC\nVARIABLE x\nD == {n \\in 1..5000000 : n = 1}\nInit == x = [[n \\in D |-> 1] EXCEPT ![1] = 2]\nNext == x' = [n \\in D |-> 2]\nInv == x = (1 :> 2)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(1),
        ),
        (
            "UnionEmptyCrossNonEmptyFuncCl",
            "---- MODULE UnionEmptyCrossNonEmptyFuncCl ----\nEXTENDS Naturals, FiniteSets, TLC\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {s \\in (1..5000000) \\cup ({} \\X Nat) : s = 1}\n  IN /\\ [k \\in (({} \\X Nat) \\cup (1..3)) |-> k] = <<1, 2, 3>>\n     /\\ [({} \\X Nat) -> {1, 2}] = {<<>>}\n     /\\ [D -> {1, 2}] = {1 :> 1, 1 :> 2}\n     /\\ SUBSET D = {{}, {1}}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "EmptyCrossFuncSetCardErrCl",
            "---- MODULE EmptyCrossFuncSetCardErrCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == Cardinality([({} \\X Nat) -> {1, 2}]) = 1\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            75,
            None,
        ),
    ];

    for &(name, src, cfg_text, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_text);
        let (ev, ctx) = make_eval_ctx(&model);
        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };
        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter15FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter16_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter16FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter16FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter16FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter16_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "QStreamBigCl",
            "---- MODULE QStreamBigCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext ==\n  \\/ (x = 0 /\\ \\E <<a, b>> \\in (1..200) \\X (1..200) : a = 1 /\\ b = 2 /\\ x' = a + b)\n  \\/ (x = 3 /\\ x' = 3)\nInv ==\n  /\\ (\\E s \\in SUBSET (1..30) : s = {})\n  /\\ (\\E q \\in ((1..2000) \\X (1..2000)) \\X {1} : q[1][1] = 1 /\\ q[1][2] = 2 /\\ q[2] = 1)\n  /\\ ~(\\A <<a, b>> \\in (1..5000000) \\X (1..5000000) : a < 0)\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "ChooseSub25Cl",
            "---- MODULE ChooseSub25Cl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == (CHOOSE s \\in SUBSET (1..25) : s = {}) = {} /\\ (CHOOSE s \\in SUBSET (1..25) : 1 \\in s) = {1}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "ChooseCrossBigErrCl",
            "---- MODULE ChooseCrossBigErrCl ----\nEXTENDS Naturals\nASSUME (CHOOSE <<a, b>> \\in (1..5000000) \\X (1..5000000) : a = 1 /\\ b = 2) = <<1, 2>>\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            10,
            None,
        ),
        (
            "CborSetPredBigCl",
            "---- MODULE CborSetPredBigCl ----\nEXTENDS Naturals, CBOR\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == FromCBOR(ToCBOR({n \\in 1..1050000 : n = 1 \\/ n = 2})) = {1, 2}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "UnionMultiEmptyCrossCl",
            "---- MODULE UnionMultiEmptyCrossCl ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  /\\ Cardinality(({} \\X Nat) \\cup ({} \\X STRING)) = 0\n  /\\ Cardinality([(({} \\X Nat) \\cup ({} \\X STRING)) -> {1, 2}]) = 1\n  /\\ [n \\in (({} \\X Nat) \\cup ({} \\X STRING)) |-> 1] = <<>>\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "BagToSetEmptyCrossErrCl",
            "---- MODULE BagToSetEmptyCrossErrCl ----\nEXTENDS Naturals, Bags\nASSUME BagToSet([n \\in ({} \\X Nat) |-> 1]) = {}\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            10,
            None,
        ),
        (
            "OversizedLazyFuncVarCl",
            "---- MODULE OversizedLazyFuncVarCl ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == f = [p \\in (1..5000000) \\X {1} |-> 1] /\\ x = 0\nNext == x' = x + 1 /\\ f' = f\nInv == x < 2\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            12,
            None,
        ),
    ];

    for &(name, src, cfg_src, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter16FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17_findings_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17FastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter17FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter17FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, Option<u64>)] = &[
        (
            "ActForall5MCl",
            "---- MODULE ActForall5MCl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ \\A k \\in 1..5000000 : k > 0 /\\ x' = 1\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "ActForall3000Cl",
            "---- MODULE ActForall3000Cl ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ \\A k \\in 1..3000 : k > 0 /\\ x' = 1\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "InitForall3000Cl",
            "---- MODULE InitForall3000Cl ----\nEXTENDS Naturals\nVARIABLE x\nInit == \\A k \\in 1..3000 : k > 0 /\\ x = 1\nNext == x = 1 /\\ x' = 2\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "LazyFuncSymNoLiveCl",
            "---- MODULE LazyFuncSymNoLiveCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X {1} |-> x]\nNext == \\E y \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, 1>>] = y]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "LazyFuncSymLiveCl",
            "---- MODULE LazyFuncSymLiveCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X {1} |-> x]\nNext == \\E y \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, 1>>] = y]\nLive == []<>(x \\in A)\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nPROPERTY Live\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(2),
        ),
        (
            "ExistsUnionBigCl",
            "---- MODULE ExistsUnionBigCl ----\nEXTENDS Naturals\nASSUME (\\E s \\in (SUBSET (1..25)) \\cup {{100}} : s = {}) /\\ (\\E p \\in ((1..5000) \\X (1..5000)) \\cup {<<1, 2>>} : p = <<1, 2>>)\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(1),
        ),
        (
            "BagsLazyBigCl",
            "---- MODULE BagsLazyBigCl ----\nEXTENDS Naturals, Bags\nB == [n \\in (1..5000000) \\X {1} |-> 2]\nASSUME BagIn(<<1, 1>>, B) /\\ CopiesIn(<<1, 1>>, B) = 2 /\\ ~BagIn(<<0, 1>>, B) /\\ CopiesIn(<<0, 1>>, B) = 0\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(1),
        ),
        (
            "ToJsonObjectEmptyCl",
            "---- MODULE ToJsonObjectEmptyCl ----\nEXTENDS Naturals, Json\nASSUME ToJsonObject({}) = \"{}\"\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            Some(1),
        ),
    ];

    for &(name, src, cfg_src, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter17FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                if let Some(d) = exp_dist {
                    assert!(
                        matches!(out, CheckOutcome::Success(s) if s.distinct_states == d),
                        "{name} ({tag}) node {nid} expected distinct_states={d}, got {out:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17b_nonconst_lazy_func_except_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17bFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17bFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17bFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17b_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, i32, u64)] = &[
        (
            "Adv2dSmallCl",
            "---- MODULE Adv2dSmallCl ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 1 /\\ f' = [f EXCEPT ![<<1, 1>>] = 1]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            1,
        ),
        (
            "Adv2dBigCl",
            "---- MODULE Adv2dBigCl ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5000000) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 1 /\\ f' = [f EXCEPT ![<<1, 1>>] = 1]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            1,
        ),
        (
            "Adv2eSmallCl",
            "---- MODULE Adv2eSmallCl ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 2 /\\ (f' = [[f EXCEPT ![<<1, 1>>] = 2] EXCEPT ![<<1, 2>>] = 1] \\/ f' = [[f EXCEPT ![<<1, 2>>] = 1] EXCEPT ![<<1, 1>>] = 2])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            2,
        ),
        (
            "Adv2eBigCl",
            "---- MODULE Adv2eBigCl ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5000000) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 2 /\\ (f' = [[f EXCEPT ![<<1, 1>>] = 2] EXCEPT ![<<1, 2>>] = 1] \\/ f' = [[f EXCEPT ![<<1, 2>>] = 1] EXCEPT ![<<1, 1>>] = 2])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            2,
        ),
        (
            "Adv2aSmallCl",
            "---- MODULE Adv2aSmallCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A, w \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, z>>] = w]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            8,
        ),
        (
            "Adv2aBigCl",
            "---- MODULE Adv2aBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A, w \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, z>>] = w]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            8,
        ),
        (
            "Adv2cSmallCl",
            "---- MODULE Adv2cSmallCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A : x' = y /\\ f' = [[f EXCEPT ![<<1, z>>] = y] EXCEPT ![<<1, y>>] = z]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            6,
        ),
        (
            "Adv2cBigCl",
            "---- MODULE Adv2cBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A : x' = y /\\ f' = [[f EXCEPT ![<<1, z>>] = y] EXCEPT ![<<1, y>>] = z]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            6,
        ),
        (
            "Adv2DynTextSymCl",
            "---- MODULE Adv2DynTextSymCl ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A : x' = y /\\ f' = [[f EXCEPT ![<<1, z>>] = ToString(y)] EXCEPT ![<<1, y>>] = ToString(z)]\n====\n",
            "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            0,
            9,
        ),
    ];

    for &(name, src, cfg_src, exp_rc, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter17bFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                );
                assert!(
                    matches!(out, CheckOutcome::Success(s) if s.distinct_states == exp_dist),
                    "{name} ({tag}) node {nid} expected distinct_states={exp_dist}, got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17c_sym3_bounded_big_multi_node_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17cFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17cFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17cFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17c_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17cSym3BoundedSmallCl",
            "---- MODULE Iter17cSym3BoundedSmallCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..3) \\X (S \\X {1, 2})\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = f[<<1, <<x, 2>>>>], ![<<1, <<x, 2>>>>] = y]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            1152,
            383,
        ),
        (
            "Iter17cSym3BoundedBigCl",
            "---- MODULE Iter17cSym3BoundedBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..5000000) \\X (S \\X {1, 2})\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = f[<<1, <<x, 2>>>>], ![<<1, <<x, 2>>>>] = y]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            1152,
            383,
        ),
        (
            "Iter17cNestedUnionBigCl",
            "---- MODULE Iter17cNestedUnionBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..5000000) \\X ((S \\X {1}) \\cup (S \\X {2}))\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = y]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            60,
            19,
        ),
        (
            "Iter17cNestedRecBigCl",
            "---- MODULE Iter17cNestedRecBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..5000000) \\X [a: S, b: {1, 2}]\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2].a ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, [a |-> x, b |-> 1]>>] = y]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            60,
            19,
        ),
        (
            "Iter17cNestedSetPredBigCl",
            "---- MODULE Iter17cNestedSetPredBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..5000000) \\X {p \\in S \\X {1, 2} : p[2] = 1}\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = y]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            60,
            19,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter17cFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17d_gate_retry_all_four_bugs_multi_node_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17dFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17dFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17dFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17d_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17dSetPredCapSymSmallCl",
            "---- MODULE Iter17dSetPredCapSymSmallCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, sp, f\nReadX(v) == x = v\nSp == {p \\in (1..3) \\X S : ReadX(p[2]) /\\ p[1] = 1}\nFn(v) == [p \\in (1..3) \\X S |-> IF p[1] = 1 THEN v ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ sp = Sp /\\ f = Fn(x)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ sp' = Sp /\\ f' = Fn(x)\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            54,
            5,
        ),
        (
            "Iter17dSetPredCapSymBigCl",
            "---- MODULE Iter17dSetPredCapSymBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, sp, f\nReadX(v) == x = v\nSp == {p \\in (1..5000000) \\X S : ReadX(p[2]) /\\ p[1] = 1}\nFn(v) == [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN v ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ sp = Sp /\\ f = Fn(x)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ sp' = Sp /\\ f' = Fn(x)\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            54,
            5,
        ),
        (
            "Iter17dAdv2aBigMixedNoStepCl",
            "---- MODULE Iter17dAdv2aBigMixedNoStepCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES k, x, f\nInit == k \\in {1, 2, 3} /\\ x \\in S /\\ f = [n \\in 1..5000000 |-> IF n = 1 THEN x ELSE k]\nNext == k' = k /\\ FALSE\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            3,
        ),
        (
            "Iter17dUnenumSetPredWireBigCl",
            "---- MODULE Iter17dUnenumSetPredWireBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == {q \\in (1..5000000) \\X S : q[1] <= 2}\nVARIABLES x, f\nInit == x \\in S /\\ f = [q \\in Dom |-> IF q[2] = x THEN 1 ELSE 0]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, y>>] = 2]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            27,
            8,
        ),
        (
            "Iter17dNestedSetPredGt1MBigCl",
            "---- MODULE Iter17dNestedSetPredGt1MBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nSub == {n \\in 1..5000000 : n <= 2}\nDom == S \\X Sub\nVARIABLES x, f\nInit == x \\in S /\\ f = [q \\in Dom |-> IF q[1] = x THEN 1 ELSE 0]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<y, 1>>] = 2]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            27,
            8,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter17dFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17e_gate17d_remediation_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17eFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17eFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17eFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17e_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17eBNoDepthBigCl",
            "---- MODULE Iter17eBNoDepthBigCl ----\nEXTENDS Naturals\nCONSTANT S\nVARIABLES x, f\nInit == x \\in S /\\ f = [p \\in (1..5000000) \\X S |-> p[2]]\nNext == \\E y \\in S : x' = y /\\ f' = [p \\in (1..5000000) \\X S |-> p[2]]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            12,
            3,
        ),
        (
            "Iter17eLocalIdBoundBigCl",
            "---- MODULE Iter17eLocalIdBoundBigCl ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> k]\nNext == \\E u \\in {1} : x' = 3 - x /\\ f' = [k \\in 1..5000000 |-> k]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            3,
            2,
        ),
        (
            "Iter17eTwoHopOpCallBigCl",
            "---- MODULE Iter17eTwoHopOpCallBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, f\nLeaf(v, q) == IF q[1] = 1 THEN v ELSE q[2]\nHop(v, q) == Leaf(v, q)\nInit == x \\in S /\\ y \\in S /\\ f = [p \\in (1..5000000) \\X S |-> Hop(x, p)]\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ f' = [p \\in (1..5000000) \\X S |-> Hop(x, p)]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            54,
            5,
        ),
        (
            "Iter17eLetBindStateVarPrimeBigCl",
            "---- MODULE Iter17eLetBindStateVarPrimeBigCl ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> LET v == x IN IF v = 1 THEN 1 ELSE 2]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET v == x IN IF v' = 1 THEN 1 ELSE 2]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            5,
            2,
        ),
        (
            "Iter17eLetLocalOpPrimeBigCl",
            "---- MODULE Iter17eLetLocalOpPrimeBigCl ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET L(a) == a' IN IF L(x) = 1 THEN 1 ELSE 2]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            5,
            2,
        ),
        (
            "Iter17eFnInitNextBigCl",
            "---- MODULE Iter17eFnInitNextBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, z, f\nFn(a, b) == [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN a ELSE IF p[1] = 2 THEN b ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ z \\in S /\\ f = Fn(x, y)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ z' = z /\\ f' = Fn(x', y')\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            72,
            5,
        ),
        (
            "Iter17ePrimeOnlyLoopBigCl",
            "---- MODULE Iter17ePrimeOnlyLoopBigCl ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE k]\nNext == x' = 3 - x /\\ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE k]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            3,
            2,
        ),
        (
            "Iter17ePrimeOnlyNextBigCl",
            "---- MODULE Iter17ePrimeOnlyNextBigCl ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, f\nInit == x \\in S /\\ y \\in S /\\ f = [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN x ELSE p[2]]\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ f' = [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN x' ELSE p[2]]\n====\n",
            "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            27,
            2,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let fe = F6Iter17eFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17f_gate17e_remediation_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17fFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17fFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17fFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17f_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        workers: 1,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17fNestedLetCaptureBigCl",
            "---- MODULE Iter17fNestedLetCaptureBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> {1}]\nNext == x' \\in {1, 2} /\\ f' = [k \\in 1..5000000 |-> LET a == x' + 1 IN LET g(u) == a + u + (k % 2) IN {j \\in {1, 2} : g(j) >= 4}]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            7,
            3,
        ),
        (
            "Iter17fLetAtomPrimeFoldBigCl",
            "---- MODULE Iter17fLetAtomPrimeFoldBigCl ----\nEXTENDS Integers\nCONSTANTS A, B\nVARIABLES x, f\nInit == x = A /\\ f = [k \\in 1..5000000 |-> A]\nNext == x' \\in {A, B} /\\ (f' = [k \\in 1..5000000 |-> LET m == x' IN LET r == m IN r] \\/ f' = [k \\in 1..5000000 |-> x'])\n====\n",
            "CONSTANTS A = A\nB = B\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            2,
        ),
        (
            "Iter17fHo2HopLocalOpBigCl",
            "---- MODULE Iter17fHo2HopLocalOpBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nH1(Op(_), v) == Op(v)\nH2(Op(_), v) == H1(Op, v)\nHelper(a) == LET t == a IN t'\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {1, 2} /\\ (f' = [k \\in 1..5000000 |-> H2(Helper, x)] \\/ f' = [k \\in 1..5000000 |-> x'])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            2,
        ),
        (
            "Iter17fLetShadowReentrancyBigCl",
            "---- MODULE Iter17fLetShadowReentrancyBigCl ----\nEXTENDS Integers\nVARIABLES x, y, f\nOuter(a, b) == LET x_loc == a IN x_loc + b\nInit == x = 0 /\\ y = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {0, 1} /\\ y' \\in {1, 2} /\\ (f' = [k \\in 1..5000000 |-> LET x_loc == 100 IN Outer(x', y')] \\/ f' = [k \\in 1..5000000 |-> x' + y'])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            33,
            4,
        ),
        (
            "Iter17fExceptPrimeUnchangedBigCl",
            "---- MODULE Iter17fExceptPrimeUnchangedBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE k]\nNext == x' \\in {1, 2} /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE k])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            10,
            2,
        ),
        (
            "Iter17fEnabledInLazyFuncBigCl",
            "---- MODULE Iter17fEnabledInLazyFuncBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nAct == x = 0 /\\ x' = 1\nInit == x = 0 /\\ f = [k \\in 1..5000000 |-> IF ENABLED Act THEN 1 ELSE 0]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> IF ENABLED Act THEN 1 ELSE 0]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            4,
        ),
        (
            "Iter17fLetPrimeInEnabledBigCl",
            "---- MODULE Iter17fLetPrimeInEnabledBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nAct == x = 0 /\\ x' = 1\nInit == x = 0 /\\ f = [k \\in 1..5000000 |-> ENABLED Act]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET t == x' IN (ENABLED Act) /\\ (t = 1)]\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            4,
        ),
        (
            "Iter17fUnchangedEnabledInitBigCl",
            "---- MODULE Iter17fUnchangedEnabledInitBigCl ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x = 0 /\\ ENABLED (UNCHANGED x) /\\ y = 0 /\\ f = [k \\in 1..5000000 |-> ENABLED (UNCHANGED x)]\nNext == x' \\in {0, 1} /\\ y' = 1 - y /\\ UNCHANGED f\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            4,
        ),
        (
            "Iter17fExceptDomainAlphaBigCl",
            "---- MODULE Iter17fExceptDomainAlphaBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nBase1 == [p \\in 1..5000000 |-> p]\nBase2 == [q \\in 1..5000000 |-> q]\nInit == x = 0 /\\ f = [k \\in DOMAIN ([Base1 EXCEPT ![1] = @ + x]) |-> x]\nNext == x' \\in {0, 1} /\\ (f' = [k \\in DOMAIN ([Base1 EXCEPT ![1] = @ + x']) |-> x'] \\/ f' = [k \\in DOMAIN ([Base2 EXCEPT ![1] = @ + x']) |-> x'])\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            9,
            2,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17fFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17g_symmetry_lazy_const_and_setpred_cluster_parity() {
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17gFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17gFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17gFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17g_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17gSymLazyOverrideSmallCl",
            "---- MODULE Iter17gSymLazyOverrideSmallCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> IF k = 1 THEN x' ELSE m1])\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17gSymLazyOverrideBigCl",
            "---- MODULE Iter17gSymLazyOverrideBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE m1])\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17gSymSetPredConstSmallCl",
            "---- MODULE Iter17gSymSetPredConstSmallCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..3 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..3 : (k = 1 /\\ x' = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17gSymSetPredConstBigCl",
            "---- MODULE Iter17gSymSetPredConstBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ x' = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17gSymLazyOpConstSmallCl",
            "---- MODULE Iter17gSymLazyOpConstSmallCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == IF k = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Helper(k, x')])\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17gSymLazyOpConstBigCl",
            "---- MODULE Iter17gSymLazyOpConstBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == IF k = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Helper(k, x')])\n====\n",
            sym_cfg,
            15,
            2,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17gFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17h_wire_fold_let_and_rec_prime_cluster_parity() {
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17hFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17hFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17hFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17h_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let sym_two_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\n    m2 = m2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17hSymUnfoldedLetOpSmallCl",
            "---- MODULE Iter17hSymUnfoldedLetOpSmallCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ f' = [k \\in 1..3 |-> LET G(u) == IF u = 1 THEN x' ELSE m1 IN G(k)]\n====\n",
            sym_cfg,
            9,
            2,
        ),
        (
            "Iter17hSymUnfoldedLetOpBigCl",
            "---- MODULE Iter17hSymUnfoldedLetOpBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ f' = [k \\in 1..5000000 |-> LET G(u) == IF u = 1 THEN x' ELSE m1 IN G(k)]\n====\n",
            sym_cfg,
            9,
            2,
        ),
        (
            "Iter17hLambdaLetSymLazyBigCl",
            "---- MODULE Iter17hLambdaLetSymLazyBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nApply2(Op(_, _), a, b) == Op(a, b)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET L(u, v) == IF u = 1 THEN v ELSE m2 IN Apply2(L, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Apply2(LAMBDA u, v : IF u = 1 THEN v ELSE m2, k, x')])\n====\n",
            sym_two_cfg,
            15,
            2,
        ),
        (
            "Iter17hNestedOpChainShadowBigCl",
            "---- MODULE Iter17hNestedOpChainShadowBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nInner(k, v) == LET a == IF k = 1 THEN v ELSE m2\n                   k1 == k + 0\n               IN IF k1 = 1 THEN a ELSE m1\nMid(k, v) == LET x1 == Inner(k, v)\n                 x2 == Inner(2, m1)\n             IN IF k = 1 THEN x1 ELSE x2\nOuter(k, v) == LET a == Mid(k, v)\n                   v2 == [j \\in {1, 2} |-> IF j = 1 THEN a ELSE m1]\n               IN v2[1]\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Outer(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Outer(k, x')])\n====\n",
            sym_two_cfg,
            15,
            2,
        ),
        (
            "Iter17hRecPrimeBigCl",
            "---- MODULE Iter17hRecPrimeBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> R(k, x)]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ f' = [k \\in 1..5000000 |-> R(k, x')]\n====\n",
            plain_cfg,
            6,
            2,
        ),
        (
            "Iter17hRecSetPredMultiHopBigCl",
            "---- MODULE Iter17hRecSetPredMultiHopBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nHop(k, v) == R(k, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ Hop(k, x') = m1) \\/ k > 1} \\/ A' = ({k \\in 1..5000000 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1})')\n====\n",
            sym_cfg,
            15,
            2,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17hFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17i_remediation_cluster_parity() {
    use eistla_ir::{AVal, Bump, EvalResult, HirExpr, OpId, State, StrId, Value};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::eval::HirEvaluator;
    use eistla_runtime::fast_ctx::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache,
    };

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17iFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17iFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17iFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17i_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let sym_two_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\n    m2 = m2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let cases: &[(&str, &str, &str, u64, u64)] = &[
        (
            "Iter17iDirectLetAliasBigCl",
            "---- MODULE Iter17iDirectLetAliasBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET u == k IN IF u = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> LET u == k IN IF u = 1 THEN x' ELSE m1])\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17iMultiHopLambdaExceptBigCl",
            "---- MODULE Iter17iMultiHopLambdaExceptBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nBaseOp(u, v) == IF u = 1 THEN v ELSE m2\nHop1(Op(_, _), a, b) == Op(a, b)\nHop2(Op(_, _), a, b) == LET L(u, w) == Hop1(Op, u, w) IN L(a, b)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Hop2(BaseOp, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Hop2(LAMBDA u, v : LET w == u + 0 IN BaseOp(w, v), k, x')])\n====\n",
            sym_two_cfg,
            15,
            2,
        ),
        (
            "Iter17iPrimedLetAliasInHelperBigCl",
            "---- MODULE Iter17iPrimedLetAliasInHelperBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == LET u == k IN IF u = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> Helper(k, x')] \\/ f' = ([k \\in 1..5000000 |-> Helper(k, x)])')\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17iLetPrimeWrapperBigCl",
            "---- MODULE Iter17iLetPrimeWrapperBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET a == R(k, x) IN a]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> LET a == R(k, x') IN a] \\/ f' = ([k \\in 1..5000000 |-> LET a == R(k, x) IN a])')\n====\n",
            sym_cfg,
            9,
            1,
        ),
        (
            "Iter17iDeepDagLetBigCl",
            "---- MODULE Iter17iDeepDagLetBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> LET x0 == k x1 == x0 + x0 x2 == x1 + x1 x3 == x2 + x2 x4 == x3 + x3 x5 == x4 + x4 x6 == x5 + x5 x7 == x6 + x6 x8 == x7 + x7 x9 == x8 + x8 x10 == x9 + x9 x11 == x10 + x10 x12 == x11 + x11 x13 == x12 + x12 x14 == x13 + x13 x15 == x14 + x14 x16 == x15 + x15 x17 == x16 + x16 x18 == x17 + x17 x19 == x18 + x18 x20 == x19 + x19 x21 == x20 + x20 x22 == x21 + x21 x23 == x22 + x22 x24 == x23 + x23 x25 == x24 + x24 IN IF k = 1 THEN x ELSE x25]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> LET x0 == k x1 == x0 + x0 x2 == x1 + x1 x3 == x2 + x2 x4 == x3 + x3 x5 == x4 + x4 x6 == x5 + x5 x7 == x6 + x6 x8 == x7 + x7 x9 == x8 + x8 x10 == x9 + x9 x11 == x10 + x10 x12 == x11 + x11 x13 == x12 + x12 x14 == x13 + x13 x15 == x14 + x14 x16 == x15 + x15 x17 == x16 + x16 x18 == x17 + x17 x19 == x18 + x18 x20 == x19 + x19 x21 == x20 + x20 x22 == x21 + x21 x23 == x22 + x22 x24 == x23 + x23 x25 == x24 + x24 IN IF k = 1 THEN x' ELSE x25])\n====\n",
            plain_cfg,
            10,
            2,
        ),
        (
            "Iter17iRecLetPrimeBigCl",
            "---- MODULE Iter17iRecLetPrimeBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x')] \\/ f' = ([k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)])')\n====\n",
            sym_cfg,
            9,
            1,
        ),
        (
            "Iter17iRecHorizHoPrimeBigCl",
            "---- MODULE Iter17iRecHorizHoPrimeBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _, _)\nR(Op(_), k, v) == IF k <= 1 THEN Op(v) ELSE R(Op, 1, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> R(LAMBDA z : z, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> R(LAMBDA z : z, k, x')] \\/ f' = ([k \\in 1..5000000 |-> R(LAMBDA z : z, k, x)])')\n====\n",
            sym_cfg,
            9,
            1,
        ),
        (
            "Iter17iFuncAppExceptSymBigCl",
            "---- MODULE Iter17iFuncAppExceptSymBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nOuter(k, v) == LET a == IF k = 1 THEN v ELSE m2  v2 == [j \\in {1, 2} |-> IF j = 1 THEN a ELSE m1]  v3 == [v2 EXCEPT ![2] = m2] IN v3[1]\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Outer(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Outer(k, x')])\n====\n",
            sym_two_cfg,
            15,
            2,
        ),
        (
            "Iter17iRecStateVarHelperBigCl",
            "---- MODULE Iter17iRecStateVarHelperBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nStateHelper == x\nRECURSIVE R(_)\nR(k) == IF k <= 1 THEN StateHelper ELSE R(1)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> R(k)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = ([k \\in 1..5000000 |-> R(k)])' \\/ f' = [k \\in 1..5000000 |-> StateHelper])\n====\n",
            sym_cfg,
            15,
            2,
        ),
        (
            "Iter17iRecSetPredStateHelperBigCl",
            "---- MODULE Iter17iRecSetPredStateHelperBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nStateHelper == x\nRECURSIVE R(_)\nR(k) == IF k <= 1 THEN StateHelper ELSE R(1)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(k) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = ({k \\in 1..5000000 : (k = 1 /\\ R(k) = m1) \\/ k > 1})' \\/ A' = {k \\in 1..5000000 : (k = 1 /\\ StateHelper = m1) \\/ k > 1})\n====\n",
            sym_cfg,
            15,
            2,
        ),
    ];

    for &(name, src, cfg_src, exp_gen, exp_dist) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let ev_n = HirEvaluator::new(Arc::clone(&model_c.spec));
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17iFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                assert_eq!(
                    rc, 0,
                    "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                );
                assert!(
                    matches!(
                        out,
                        CheckOutcome::Success(s)
                            if s.distinct_states == exp_dist && s.states_generated == exp_gen
                    ),
                    "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17j_findings_1_to_6_cluster_parity() {
    type ClusterCase<'a> = (&'a str, &'a str, &'a str, Option<(u64, u64)>);

    use eistla_ir::{
        AVal, Bump, EvalContext, EvalResult, HirExpr, OpId, State, StrId, Transition, Value,
    };
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
        format_outcome_and_exit_code,
    };

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17jFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17jFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17jFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17j_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

    let defs_a: String = std::iter::once("a0 == a".to_owned())
        .chain((1..25).map(|i| format!("a{i} == a{} + a{}", i - 1, i - 1)))
        .collect::<Vec<_>>()
        .join("\n    ");
    let defs_y: String = std::iter::once("y0 == 1".to_owned())
        .chain((1..25).map(|i| format!("y{i} == y{} + y{}", i - 1, i - 1)))
        .collect::<Vec<_>>()
        .join("\n    ");
    let diamond_src = format!(
        "---- MODULE Iter17jFastActDiamondBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {defs_a}\n  IN (x' = a /\\ f' = {{k \\in 1..5000000 : LET {defs_y} IN (k = 1 /\\ y24 > 0 /\\ a24 >= 0) \\/ (k = 2 /\\ x' = 1)}})\n====\n"
    );

    let cases: &[ClusterCase<'_>] = &[
        (
            "Iter17jWireExceptClusterBigCl",
            "---- MODULE Iter17jWireExceptClusterBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 0 /\\ f = [[k \\in 1..5000000 |-> k] EXCEPT ![2][1] = 99]\nNext == x' = f[1] /\\ f' = f\n====\n",
            plain_cfg,
            None,
        ),
        (
            "Iter17jWireExceptFieldClusterBigCl",
            "---- MODULE Iter17jWireExceptFieldClusterBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 0 /\\ f = [[k \\in 1..5000000 |-> k] EXCEPT !.foo = 99]\nNext == x' = f[1] /\\ f' = f\n====\n",
            plain_cfg,
            None,
        ),
        (
            "Iter17jBadExceptWireFoldBigCl",
            "---- MODULE Iter17jBadExceptWireFoldBigCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {0, 1} /\\ f = [k \\in 1..5000000 |-> [[j \\in 1..5000000 |-> j] EXCEPT ![2][1] = 99][k]]\nNext == x' = 1 - x /\\ f' = [k \\in 1..5000000 |-> k]\n====\n",
            plain_cfg,
            Some((6, 4)),
        ),
        (
            "Iter17jTotalHeteroWireBigCl",
            "---- MODULE Iter17jTotalHeteroWireBigCl ----\nEXTENDS Integers\nVARIABLES x, A\nInit == x = 0 /\\ A = {k \\in 1..5000000 : k = \"a\"}\nNext == x' = (IF 1 \\in A THEN 1 ELSE 0) /\\ A' = A\n====\n",
            plain_cfg,
            None,
        ),
        (
            "Iter17jTotalHeteroWire2BigCl",
            "---- MODULE Iter17jTotalHeteroWire2BigCl ----\nEXTENDS Integers\nVARIABLES x, A\nInit == x = 0 /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (k = \"a\")}\nNext == x' = (IF 2 \\in A THEN 1 ELSE 0) /\\ A' = A\n====\n",
            plain_cfg,
            None,
        ),
        (
            "Iter17jLetOutsideBothPrimeBigCl",
            "---- MODULE Iter17jLetOutsideBothPrimeBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x]\nNext == \\E nx \\in S : x' = nx /\\ LET cur == x IN (f' = [k \\in 1..5000000 |-> IF k = 1 THEN (cur)' ELSE cur] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE x])\n====\n",
            sym_cfg,
            Some((15, 2)),
        ),
        (
            "Iter17jRecLetGroupStateVarBigCl",
            "---- MODULE Iter17jRecLetGroupStateVarBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x]\nNext == \\E nx \\in S : x' = nx /\\ LET RECURSIVE A(_), B(_) A(n) == IF n <= 0 THEN x ELSE B(n - 1) B(n) == IF n <= 0 THEN x ELSE A(n - 1) IN (f' = [k \\in 1..5000000 |-> IF k = 1 THEN (A(1))' ELSE A(1)] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE x])\n====\n",
            sym_cfg,
            Some((15, 2)),
        ),
        (
            "Iter17jFastActDiamondBigCl",
            &diamond_src,
            plain_cfg,
            Some((7, 3)),
        ),
        (
            "Iter17jRec2StepSetPredUnchBigCl",
            "---- MODULE Iter17jRec2StepSetPredUnchBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 0 THEN v ELSE IF k = 1 THEN R(0, v) ELSE R(1, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(2, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ R(2, x') = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
            sym_cfg,
            Some((15, 2)),
        ),
        (
            "Iter17jRec6StepUnunfoldedBigCl",
            "---- MODULE Iter17jRec6StepUnunfoldedBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 0 THEN v ELSE R(k - 1, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(6, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ R(6, x') = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
            sym_cfg,
            Some((15, 2)),
        ),
    ];

    for &(name, src, cfg_src, expected) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17jFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                match expected {
                    Some((exp_gen, exp_dist)) => {
                        assert_eq!(
                            rc, 0,
                            "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                        );
                        assert!(
                            matches!(
                                out,
                                CheckOutcome::Success(s)
                                    if s.distinct_states == exp_dist && s.states_generated == exp_gen
                            ),
                            "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                        );
                    }
                    None => {
                        assert_eq!(
                            rc, 75,
                            "{name} ({tag}) node {nid} expected 75, got {rc}: {txt}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17k_findings_1_to_4_cluster_parity() {
    // Result: Ok((gen, dist)) or Err(exit_code).
    type ClusterCase<'a> = (&'a str, &'a str, &'a str, Result<(u64, u64), i32>);

    use eistla_ir::{
        AVal, Bump, EvalContext, EvalResult, HirExpr, OpId, State, StrId, Transition, Value,
    };
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
        format_outcome_and_exit_code,
    };

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17kFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17kFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17kFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17k_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

    let defs_state: String = std::iter::once("a0 == x".to_owned())
        .chain((1..30).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");
    let state_diamond_src = format!(
        "---- MODULE Iter17kStateDiamond30Cl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {defs_state}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a29 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );
    let defs_fib: String = std::iter::once("a0 == x a1 == a".to_owned())
        .chain((2..75).map(|i| format!("a{i} == (a{0} + a{1}) % 997", i - 1, i - 2)))
        .collect::<Vec<_>>()
        .join(" ");
    let fib_diamond_src = format!(
        "---- MODULE Iter17kFibDiamond75Cl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {defs_fib}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a74 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );

    let cases: &[ClusterCase<'_>] = &[
        (
            "Iter17kProbeAExceptAtErrCl",
            "---- MODULE Iter17kProbeAExceptAtErrCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (1 \\div 0) ELSE k] v3 == [v2 EXCEPT ![2] = @] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
            plain_cfg,
            Err(255),
        ),
        (
            "Iter17kProbeA2ExceptAtTypeErrCl",
            "---- MODULE Iter17kProbeA2ExceptAtTypeErrCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (k = \"a\") ELSE k] v3 == [v2 EXCEPT ![2] = @] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
            plain_cfg,
            Err(75),
        ),
        (
            "Iter17kExceptConstOnErrBaseCl",
            "---- MODULE Iter17kExceptConstOnErrBaseCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (k = \"a\") ELSE k] v3 == [v2 EXCEPT ![2] = 99] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
            plain_cfg,
            Err(75),
        ),
        (
            "Iter17kStateDiamond30Cl",
            &state_diamond_src,
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17kFibDiamond75Cl",
            &fib_diamond_src,
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17kAtomEqBadBigCl",
            "---- MODULE Iter17kAtomEqBadBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (k = m1)}\nNext == x' = x /\\ (IF 2 \\in A THEN A' = A ELSE A' = A)\n====\n",
            sym_cfg,
            Ok((4, 1)),
        ),
        (
            "Iter17kAtomEqOkBigCl",
            "---- MODULE Iter17kAtomEqOkBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (x = m1 /\\ k = 2)}\nNext == x' = x /\\ (IF 2 \\in A THEN A' = A ELSE A' = A)\n====\n",
            sym_cfg,
            Ok((5, 2)),
        ),
        (
            "Iter17kRecLetGroupDeep6Cl",
            "---- MODULE Iter17kRecLetGroupDeep6Cl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ LET x_alias == x  RECURSIVE P(_), Q(_)  P(n) == IF n <= 0 THEN x_alias ELSE Q(n - 1)  Q(n) == IF n <= 0 THEN x_alias ELSE P(n - 1) IN (f' = [f EXCEPT ![1] = (P(6))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ (P(6))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>\n====\n",
            sym_cfg,
            Ok((63, 10)),
        ),
        (
            "Iter17kRecLetGroupDeep20Cl",
            "---- MODULE Iter17kRecLetGroupDeep20Cl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ LET x_alias == x  RECURSIVE P(_), Q(_)  P(n) == IF n <= 0 THEN x_alias ELSE Q(n - 1)  Q(n) == IF n <= 0 THEN x_alias ELSE P(n - 1) IN (f' = [f EXCEPT ![1] = (P(20))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ (P(20))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>\n====\n",
            sym_cfg,
            Ok((63, 10)),
        ),
    ];

    for &(name, src, cfg_src, expected) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17kFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                match expected {
                    Ok((exp_gen, exp_dist)) => {
                        assert_eq!(
                            rc, 0,
                            "{name} ({tag}) node {nid} expected 0, got {rc}: {txt}"
                        );
                        assert!(
                            matches!(
                                out,
                                CheckOutcome::Success(s)
                                    if s.distinct_states == exp_dist && s.states_generated == exp_gen
                            ),
                            "{name} ({tag}) node {nid} expected ({exp_gen}, {exp_dist}), got {out:?}"
                        );
                    }
                    Err(exp_rc) => {
                        assert_eq!(
                            rc, exp_rc,
                            "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17l_remediation_cluster_parity() {
    use eistla_ir::{
        AVal, Bump, EvalContext, EvalResult, HirExpr, OpId, State, StrId, Transition, Value,
    };
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
        format_outcome_and_exit_code,
    };
    type ClusterCase<'a> = (&'a str, &'a str, &'a str, Result<(u64, u64), i32>);

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter17lFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17lFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17lFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("f6_iter17l_cluster");
    let _cleanup = Cleanup(dir.clone());
    let rcfg_def = RunConfig {
        check_deadlock: false,
        ..RunConfig::default()
    };
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

    let defs30: String = std::iter::once("a0 == x".to_owned())
        .chain((1..30).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");
    let defs20: String = std::iter::once("a0 == x".to_owned())
        .chain((1..20).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");
    let defs25_mixed: String = std::iter::once("a0 == x + y'".to_owned())
        .chain((1..25).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");
    let defs30_y: String = std::iter::once("a0 == y + 1".to_owned())
        .chain((1..30).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");

    let diam_pure_src = format!(
        "---- MODULE Iter17lDiamPureCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {{1, 2}} /\\ (LET {defs30} IN a29 >= 0)'\n====\n"
    );
    let diam_en_src = format!(
        "---- MODULE Iter17lDiamEnCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {{1, 2}} /\\ ENABLED (x' \\in {{1, 2}} /\\ LET {defs30} IN a29 >= 0 /\\ (a29)' >= 0)\n====\n"
    );
    let diam_unch_src = format!(
        "---- MODULE Iter17lDiamUnchCl ----\nEXTENDS Integers\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nNext == x' \\in {{1, 2}} /\\ UNCHANGED y /\\ LET {defs30_y} IN UNCHANGED <<a29>> /\\ (a29)' >= 0\n====\n"
    );
    let mixed_err_src = format!(
        "---- MODULE Iter17lMixedErrCl ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x = 1 /\\ y = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == LET {defs25_mixed} IN ((x' = 1 /\\ a24 >= 0 /\\ f' = f) \\/ (x' = 2 /\\ y' = 2 /\\ f' = f))\n====\n"
    );
    let mixed_bf_src = format!(
        "---- MODULE Iter17lMixedBfCl ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x = 1 /\\ y = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == LET {defs25_mixed} IN ((y' = 2 /\\ x' = 1 + (a24 % 5) /\\ f' = f) \\/ (y' = 3 /\\ x' = 1 + (a24 % 5) /\\ f' = f))\n====\n"
    );
    let dual_sf_src = format!(
        "---- MODULE Iter17lDualSfCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ LET {defs30} IN f' = {{k \\in 1..5000000 : (k = 1 /\\ a29 >= 0 /\\ (a29)' >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );
    let only_p_sf_src = format!(
        "---- MODULE Iter17lOnlyPSfCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ LET {defs20} IN f' = {{k \\in 1..5000000 : (k = 1 /\\ (a19)' >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );
    let both_sf_src = format!(
        "---- MODULE Iter17lBothSfCl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ LET {defs20} IN f' = {{k \\in 1..5000000 : (k = 1 /\\ a19 >= 0 /\\ (a19)' >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );

    let cases: &[ClusterCase<'_>] = &[
        (
            "Iter17lLetPrimeOrCl",
            "---- MODULE Iter17lLetPrimeOrCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET B == x' = 1 \\/ x' = 2 IN B\n====\n",
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17lLetPrimeExistsCl",
            "---- MODULE Iter17lLetPrimeExistsCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET B == \\E v \\in {1, 2} : x' = v IN B\n====\n",
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17lOpArgPrimeOrCl",
            "---- MODULE Iter17lOpArgPrimeOrCl ----\nEXTENDS Integers\nVARIABLES x, y\nOp(a) == (x' = 1 /\\ a' = 1) \\/ (x' = 2 /\\ a' = 2)\nInit == x = 0 /\\ y = 0\nNext == Op(y)\n====\n",
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17lActionComposeCl",
            "---- MODULE Iter17lActionComposeCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET B == (x' = x + 1 \\/ x' = x + 2) IN (x < 3 /\\ x' = x + 1) \\cdot B\n====\n",
            plain_cfg,
            Ok((5, 5)),
        ),
        ("Iter17lDiamPureCl", &diam_pure_src, plain_cfg, Ok((7, 3))),
        ("Iter17lDiamEnCl", &diam_en_src, plain_cfg, Ok((7, 3))),
        ("Iter17lDiamUnchCl", &diam_unch_src, plain_cfg, Ok((7, 3))),
        ("Iter17lMixedErrCl", &mixed_err_src, plain_cfg, Err(75)),
        ("Iter17lMixedBfCl", &mixed_bf_src, plain_cfg, Ok((13, 6))),
        ("Iter17lDualSfCl", &dual_sf_src, plain_cfg, Ok((7, 3))),
        ("Iter17lOnlyPSfCl", &only_p_sf_src, plain_cfg, Ok((7, 3))),
        ("Iter17lBothSfCl", &both_sf_src, plain_cfg, Ok((7, 3))),
        (
            "Iter17lAtomEqIfNestedCl",
            "---- MODULE Iter17lAtomEqIfNestedCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (m1 = IF k > 1 THEN <<k, 1>> ELSE [a |-> k])}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
            sym_cfg,
            Ok((4, 1)),
        ),
        (
            "Iter17lTupleKCl",
            "---- MODULE Iter17lTupleKCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (m1 = <<k, k + 1>>)}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
            sym_cfg,
            Ok((4, 1)),
        ),
        (
            "Iter17lFuncKCl",
            "---- MODULE Iter17lFuncKCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (m1 = [j \\in {1, 2} |-> k + j])}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
            sym_cfg,
            Ok((4, 1)),
        ),
        (
            "Iter17lAtomEqTupleErrCl",
            "---- MODULE Iter17lAtomEqTupleErrCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5 : (k = 1) \\/ (m1 = <<1 \\div 0, 1>>)}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
            sym_cfg,
            Err(75),
        ),
        (
            "Iter17lIntEqIfMixedErrCl",
            "---- MODULE Iter17lIntEqIfMixedErrCl ----\nEXTENDS Integers\nVARIABLES x, A\nInit == x = 1 /\\ A = {k \\in 1..5 : (k = 1) \\/ (1 = IF k = 2 THEN \"a\" ELSE 2)}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
            plain_cfg,
            Err(75),
        ),
        (
            "Iter17lRecBvBigCl",
            "---- MODULE Iter17lRecBvBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN (f' = [f EXCEPT ![1] = (R(20))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ P(k + 29) = 30 /\\ (R(k + 19))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>)\n====\n",
            sym_cfg,
            Ok((63, 10)),
        ),
    ];

    for &(name, src, cfg_src, expected) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17lFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                match expected {
                    Ok((exp_gen, exp_dist)) => {
                        assert_eq!(rc, 0, "{name} ({tag}) node {nid} failed: {txt}");
                        if nid == 0 {
                            assert!(
                                matches!(
                                    out,
                                    CheckOutcome::Success(s)
                                        if s.distinct_states == exp_dist
                                            && s.states_generated == exp_gen
                                ),
                                "{name} ({tag}) expected ({exp_gen}, {exp_dist}), got {out:?}:\n{txt}"
                            );
                        }
                    }
                    Err(exp_rc) => {
                        assert_eq!(
                            rc, exp_rc,
                            "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17m_remediation_cluster_parity() {
    use eistla_ir::{
        AVal, Bump, EvalContext, EvalResult, HirExpr, OpId, State, StrId, Transition, Value,
    };
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
        format_outcome_and_exit_code,
    };
    type ClusterCase<'a> = (&'a str, &'a str, &'a str, Result<(u64, u64), i32>);
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter17mFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter17mFastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op_id: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op_id, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter17mFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = m4_2_scratch_dir("iter17m_cluster_parity");
    let _cleanup = Cleanup(dir.clone());
    let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let rcfg_def = RunConfig {
        mode: RunMode::Check,
        check_deadlock: false,
        ..RunConfig::default()
    };

    let defs25: String = std::iter::once("a0 == x".to_owned())
        .chain((1..25).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
        .collect::<Vec<_>>()
        .join(" ");
    let diam_en_sf_src = format!(
        "---- MODULE Iter17mDiamEnSF25Cl ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ ENABLED (x' \\in {{1, 2}} /\\ LET {defs25} IN a24 >= 0 /\\ (a24)' >= 0)) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
    );

    let cases: &[ClusterCase<'_>] = &[
        (
            "Iter17mBumpRestoreUafCl",
            "---- MODULE Iter17mBumpRestoreUafCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nApply(F(_), arg) == F(arg)\nNext == LET big == [k \\in 1..40 |-> k + 9] IN Apply(LAMBDA arg : \\E i \\in {1, 2} : (i = 1 /\\ arg[1] = 10 /\\ x' = 99 /\\ FALSE) \\/ (i = 2 /\\ LET tmp == [k \\in 1..40 |-> 777] IN tmp[1] = 777 /\\ arg[1] = 10 /\\ x' = arg[20]), big)\n====\n",
            plain_cfg,
            Ok((3, 2)),
        ),
        (
            "Iter17mAcCurPrimeCl",
            "---- MODULE Iter17mAcCurPrimeCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET t == x IN (x < 2 /\\ x' = x + 1) \\cdot (x' = x + 1 /\\ t' = x' /\\ t = x)\n====\n",
            plain_cfg,
            Ok((2, 2)),
        ),
        (
            "Iter17mAcMidCurCl",
            "---- MODULE Iter17mAcMidCurCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET t == x + 1 IN (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t = 2)\n====\n",
            plain_cfg,
            Ok((2, 2)),
        ),
        (
            "Iter17mAcEvalBoolCl",
            "---- MODULE Iter17mAcEvalBoolCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 2 /\\ IF (LET t == x IN (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t' = 2 /\\ t = 1)) THEN TRUE ELSE FALSE\n====\n",
            plain_cfg,
            Ok((2, 2)),
        ),
        (
            "Iter17mOpArgAcCl",
            "---- MODULE Iter17mOpArgAcCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nOp(a) == (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ a' = 2)\nNext == Op(x)\n====\n",
            plain_cfg,
            Ok((2, 2)),
        ),
        (
            "Iter17mOpArgExprAcCl",
            "---- MODULE Iter17mOpArgExprAcCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nOp(a, b) == (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ a = 2 /\\ b)\nNext == LET t == x + 1 IN Op(t, x = 1)\n====\n",
            plain_cfg,
            Ok((2, 2)),
        ),
        (
            "Iter17mEnAcLetCl",
            "---- MODULE Iter17mEnAcLetCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ LET t == x IN IF ENABLED ((x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t' = 2 /\\ t = 1)) THEN x' = x + 1 ELSE x' = x\n====\n",
            plain_cfg,
            Ok((3, 2)),
        ),
        (
            "Iter17mDiamEnSF25Cl",
            &diam_en_sf_src,
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17mRecBvOrNegBigCl",
            "---- MODULE Iter17mRecBvOrNegBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : k /= 1 \\/ (P(k + 29) = 30 /\\ (R(k + 19))' = m1)})\n====\n",
            sym_cfg,
            Ok((9, 2)),
        ),
        (
            "Iter17mRecBvIfBigCl",
            "---- MODULE Iter17mRecBvIfBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : IF k = 2 THEN (P(k + 29) = 30 /\\ (R(k + 19))' = m1) ELSE TRUE})\n====\n",
            sym_cfg,
            Ok((12, 3)),
        ),
        (
            "Iter17mRecBvImpliesBigCl",
            "---- MODULE Iter17mRecBvImpliesBigCl ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : (k = 1) => (P(k + 29) = 30 /\\ (R(k + 19))' = m1)})\n====\n",
            sym_cfg,
            Ok((9, 2)),
        ),
        (
            "Iter17mLetPrimeOrExactCl",
            "---- MODULE Iter17mLetPrimeOrExactCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET a == x IN (x' = 1 /\\ a' = 1) \\/ (x' = 2 /\\ a' = 2)\n====\n",
            plain_cfg,
            Ok((7, 3)),
        ),
        (
            "Iter17mLetPrimeExistsExactCl",
            "---- MODULE Iter17mLetPrimeExistsExactCl ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET a == x IN \\E v \\in {1, 2} : x' = v /\\ a' = v\n====\n",
            plain_cfg,
            Ok((7, 3)),
        ),
    ];

    for &(name, src, cfg_src, expected) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter17mFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_def);
                match expected {
                    Ok((exp_gen, exp_dist)) => {
                        assert_eq!(rc, 0, "{name} ({tag}) node {nid} failed: {txt}");
                        if nid == 0 {
                            assert!(
                                matches!(
                                    out,
                                    CheckOutcome::Success(s)
                                        if s.distinct_states == exp_dist
                                            && s.states_generated == exp_gen
                                ),
                                "{name} ({tag}) expected ({exp_gen}, {exp_dist}), got {out:?}:\n{txt}"
                            );
                        }
                    }
                    Err(exp_rc) => {
                        assert_eq!(
                            rc, exp_rc,
                            "{name} ({tag}) node {nid} expected {exp_rc}, got {rc}: {txt}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter18_remediation_cluster_parity() {
    use eistla_ir::{
        AVal, Bump, EvalContext, EvalResult, HirExpr, OpId, State, StrId, Transition, Value,
    };
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
        format_outcome_and_exit_code,
    };
    type Iter18Case<'a> = (
        &'a str,
        &'a str,
        &'a str,
        Result<(u64, u64), (i32, u64, u64)>,
    );
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    struct F6Iter18FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for F6Iter18FastEval {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next_state, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn generate_next_with(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
            sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
        ) -> EvalResult<()> {
            self.hir.generate_next_with(ctx, next_op, state, sink)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for F6Iter18FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = std::env::temp_dir().join(format!("eistla_cluster_f6_iter18_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    let inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let inv_c_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C\n";

    // Explicit multi-node owner mapping for Bug 3: init0 on Node 0, tr1 on Node 1, tr2 on Node 2.
    let n0_init = find_int_owned_by(3, 0, 0, &[]);
    let n1_tr1 = find_int_owned_by(3, 1, 1, &[n0_init]);
    let n2_tr2 = find_int_owned_by(3, 2, 2, &[n0_init, n1_tr1]);

    let cases: &[Iter18Case<'_>] = &[
        (
            "Iter18ClFoldCmpFlippedRhsBoundsBig",
            "---- MODULE Iter18ClFoldCmpFlippedRhsBoundsBig ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (1 = k /\\ x = m1) \\/ 1 < k}\nNext == \\E nx \\in S : x' = nx /\\ A' = {k \\in 1..5000000 : IF 2 <= k /\\ 5000000 >= k THEN TRUE ELSE (x' = m1)}\n====\n",
            sym_cfg,
            Ok((9, 2)),
        ),
        (
            "Iter18ClFoldCmpNonBoundFlippedBig",
            "---- MODULE Iter18ClFoldCmpNonBoundFlippedBig ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (3 = k /\\ x = m1) \\/ (3 < k /\\ 4 <= k) \\/ (3 > k /\\ 2 >= k /\\ 2 /= k)}\nNext == \\E nx \\in S : x' = nx /\\ A' = {k \\in 1..5000000 : (k = 3 /\\ x' = m1) \\/ (k > 3 /\\ k >= 4) \\/ (k < 3 /\\ k <= 2 /\\ k /= 2)}\n====\n",
            sym_cfg,
            Ok((9, 2)),
        ),
        (
            "Iter18ClFoldCmpSimpleEqBig",
            "---- MODULE Iter18ClFoldCmpSimpleEqBig ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (3 = k /\\ x = m1) \\/ (k /= 3)}\nNext == \\E nx \\in S : x' = nx /\\ A' = {k \\in 1..5000000 : (k = 3 /\\ x' = m1) \\/ (3 /= k)}\n====\n",
            sym_cfg,
            Ok((9, 2)),
        ),
        (
            "Iter18ClTempEEUnsoundTautology",
            "---- MODULE Iter18ClTempEEUnsoundTautology ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ []<>(y = 1))\n====\n",
            prop_cfg,
            Err((255, 3, 2)),
        ),
        (
            "Iter18ClTempEEEventually",
            "---- MODULE Iter18ClTempEEEventually ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ <>(y = 1))\n====\n",
            prop_cfg,
            Err((255, 3, 2)),
        ),
        (
            "Iter18ClTempEEUnsoundWitness",
            "---- MODULE Iter18ClTempEEUnsoundWitness ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ []<>(x = y))\n====\n",
            prop_cfg,
            Err((255, 3, 2)),
        ),
        (
            "Iter18ClTempEEBoxedValid",
            "---- MODULE Iter18ClTempEEBoxedValid ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : ([](y = x) /\\ <>(y = 1))\n====\n",
            prop_cfg,
            Ok((3, 2)),
        ),
        (
            "Iter18ClTempEEBoxedFalse",
            "---- MODULE Iter18ClTempEEBoxedFalse ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : ([](y = 0) /\\ []<>(y = 1))\n====\n",
            prop_cfg,
            Err((13, 3, 2)),
        ),
        (
            "Iter18ClTempAAWitnessCheck",
            "---- MODULE Iter18ClTempAAWitnessCheck ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\AA y : ([](y = 0) => []<>(y = 1))\n====\n",
            prop_cfg,
            Err((13, 3, 2)),
        ),
        (
            "Iter18ClInvTypeErrOneTrans",
            "---- MODULE Iter18ClInvTypeErrOneTrans ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
            inv_cfg,
            Err((76, 2, 2)),
        ),
        (
            "Iter18ClInvTypeErrTwoTrans",
            "---- MODULE Iter18ClInvTypeErrTwoTrans ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {1, 2}\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
            inv_cfg,
            Err((75, 2, 2)),
        ),
        (
            "Iter18ClSymWireSetPredVariantsFixed",
            "---- MODULE Iter18ClSymWireSetPredVariantsFixed ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {1, 2}\nInv == (x = 0) \\/ ({1, 2} \\in {2, 3})\n====\n",
            inv_cfg,
            Err((75, 2, 2)),
        ),
        (
            "Iter18ClInvTypeErrRemoteRemote",
            &format!(
                "---- MODULE Iter18ClInvTypeErrRemoteRemote ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0_init}\nNext == x' \\in {{{n1_tr1}, {n2_tr2}}}\nInv == (x = {n0_init}) \\/ ({{1}} \\in {{2, 3}})\n====\n"
            ),
            inv_cfg,
            Err((75, 2, 2)),
        ),
        (
            "Iter18ClInvTypeErrFilteredTwoTrans",
            &format!(
                "---- MODULE Iter18ClInvTypeErrFilteredTwoTrans ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0_init}\nNext == x' \\in {{{n1_tr1}, 10000}}\nC == x < 10000\nInv == (x = {n0_init}) \\/ ({{1}} \\in {{2, 3}})\n====\n"
            ),
            inv_c_cfg,
            Err((75, 2, 2)),
        ),
    ];

    for (name, src, cfg_src, expected) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);
        let check_dl = !cfg_src.contains("CHECK_DEADLOCK FALSE");
        let rcfg_case = RunConfig {
            mode: RunMode::Check,
            check_deadlock: check_dl,
            ..RunConfig::default()
        };

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: check_dl,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: check_dl,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter18FastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        eistla_cluster::run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_case);
                match *expected {
                    Ok((exp_gen, exp_dist)) => {
                        assert_eq!(rc, 0, "{name} ({tag}) node {nid} failed: {txt}");
                        if nid == 0 {
                            assert!(
                                matches!(
                                    out,
                                    CheckOutcome::Success(s)
                                        if s.distinct_states == exp_dist
                                            && s.states_generated == exp_gen
                                ),
                                "{name} ({tag}) expected ({exp_gen}, {exp_dist}), got {out:?}:\n{txt}"
                            );
                        }
                    }
                    Err((exp_rc, exp_gen, exp_dist)) => {
                        assert_eq!(
                            rc, exp_rc,
                            "{name} ({tag}) node {nid} expected rc={exp_rc}, got {rc}: {txt}"
                        );
                        if nid == 0 && exp_rc != 255 {
                            let expected_txt = format!(
                                "{exp_gen} states generated, {exp_dist} distinct states found"
                            );
                            assert!(
                                txt.contains(&expected_txt),
                                "{name} ({tag}) expected `{expected_txt}`, got:\n{txt}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter18_continue_and_mixed_eval_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    type Case18b<'a> = (&'a str, &'a str, &'a str, bool, i32, &'a [&'a str]);

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct F6Iter18bFastEval {
        hir: HirEvaluator,
    }

    impl SpecEvaluator for F6Iter18bFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }

    impl FastSpecEvaluator for F6Iter18bFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir =
        std::env::temp_dir().join(format!("eistla_cluster_f6_iter18b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let n0_init = find_int_owned_by(3, 0, 0, &[]);
    let n1_tr1 = find_int_owned_by(3, 1, 1, &[n0_init]);
    let n2_tr2 = find_int_owned_by(3, 2, 2, &[n0_init, n1_tr1]);

    let inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let inv_ap_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\n";

    let cases: &[Case18b<'_>] = &[
        (
            "Iter18bContRemoteChain",
            "---- MODULE Iter18bContRemoteChain ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x < 5 /\\ x' = x + 1) \\/ (x = 5 /\\ x' = 5)\nInv == x < 3\nAP == [][x' >= x]_x\n====\n",
            inv_ap_cfg,
            true,
            0,
            &[
                "Error: Invariant Inv is violated.",
                "Model checking completed. No error has been found.",
                "7 states generated, 6 distinct states found",
            ],
        ),
        (
            "Iter18bContRemoteExplicit",
            &format!(
                "---- MODULE Iter18bContRemoteExplicit ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0_init}\nNext == (x = {n0_init} /\\ x' \\in {{{n1_tr1}, {n2_tr2}}}) \\/ (x \\in {{{n1_tr1}, {n2_tr2}}} /\\ x' = x)\nInv == x = {n0_init}\nAP == [][x' = x \\/ x = {n0_init}]_x\n====\n"
            ),
            inv_ap_cfg,
            true,
            0,
            &[
                "Error: Invariant Inv is violated.",
                "Model checking completed. No error has been found.",
                "3 distinct states found",
            ],
        ),
        (
            "Iter18bContinueTwoInvTypeErrRemote",
            &format!(
                "---- MODULE Iter18bContinueTwoInvTypeErrRemote ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0_init}\nNext == x' \\in {{{n1_tr1}, {n2_tr2}}}\nInv == (x = {n0_init}) \\/ ({{1}} \\in {{2, 3}})\n====\n"
            ),
            inv_cfg,
            true,
            75,
            &["Attempted to check equality of", "3 distinct states found"],
        ),
        (
            "Iter18bContinueInvTypeErrAndFalseRemote",
            &format!(
                "---- MODULE Iter18bContinueInvTypeErrAndFalseRemote ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0_init}\nNext == x' \\in {{{n1_tr1}, {n2_tr2}}}\nInv == IF x = {n0_init} THEN TRUE ELSE IF x = {n1_tr1} THEN ({{1}} \\in {{2, 3}}) ELSE FALSE\n====\n"
            ),
            inv_cfg,
            true,
            255,
            &[
                "Error: Invariant Inv is violated.",
                "Attempted to check equality of",
            ],
        ),
        (
            "Iter18bInvTypeErrPlusNextDivZero",
            "---- MODULE Iter18bInvTypeErrPlusNextDivZero ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x' = 1) \\/ (x' = (1 \\div 0))\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
            inv_cfg,
            false,
            255,
            &[
                "Attempted to check equality of",
                "2 states generated, 2 distinct states found",
            ],
        ),
        (
            "Iter18bInvTypeErrPlusNextDivZeroCont",
            "---- MODULE Iter18bInvTypeErrPlusNextDivZeroCont ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x' = 1) \\/ (x' = (1 \\div 0))\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
            inv_cfg,
            true,
            255,
            &[
                "Attempted to check equality of",
                "2 states generated, 2 distinct states found",
            ],
        ),
    ];

    for &(name, src, cfg_src, cont, exp_rc, req_subs) in cases {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);
        let rcfg_case = RunConfig {
            mode: RunMode::Check,
            check_deadlock: true,
            continue_on_error: cont,
            ..RunConfig::default()
        };

        let hir_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: true,
                            continue_on_error: cont,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        run_cluster_with_listener(
                            &ev_n,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        let fast_outs = {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (_, ctx_n) = make_eval_ctx(&model_c);
                        let cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: true,
                            continue_on_error: cont,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        let fe = F6Iter18bFastEval {
                            hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                        };
                        run_fast_cluster_with_listener(
                            &fe,
                            &fe,
                            &ctx_n,
                            &cfg,
                            listener,
                            ClusterRunOptions::default(),
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        for (tag, outs) in [("HIR", hir_outs), ("FAST", fast_outs)] {
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &rcfg_case);
                assert_eq!(
                    rc, exp_rc,
                    "{name} ({tag}) node {nid} expected rc={exp_rc}, got {rc}:\n{txt}"
                );
                if nid == 0 {
                    for sub in req_subs {
                        assert!(
                            txt.contains(sub),
                            "{name} ({tag}) expected `{sub}`, got:\n{txt}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter19_bugs_1_to_5_cluster_parity() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, DumpConfig, EvalResult, OpId, SpecTeConfig, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Iter19FastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for Iter19FastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for Iter19FastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir = std::env::temp_dir().join(format!("eistla_cluster_f6_iter19_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let run_3node = |tag_name: &str,
                     src: &str,
                     cfg_src: &str,
                     tweak: &(dyn Fn(bool, usize, &mut RunConfig) + Sync)| {
        let model = m4_2_load_inline_model(&dir, tag_name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);
        let mut ref_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: false,
            work_dir: model.specs_dir.clone(),
            config_path: model.config_path.clone(),
            root_module: model.root_module.clone(),
            ..RunConfig::default()
        };
        tweak(false, 0, &mut ref_cfg);
        let mut results = Vec::new();
        for is_fast in [false, true] {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            let outs = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let mut cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        tweak(is_fast, node_id, &mut cfg);
                        if is_fast {
                            let fe = Iter19FastEval {
                                hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                            };
                            run_fast_cluster_with_listener(
                                &fe,
                                &fe,
                                &ctx_n,
                                &cfg,
                                listener,
                                ClusterRunOptions::default(),
                            )
                        } else {
                            run_cluster_with_listener(
                                &ev_n,
                                &ctx_n,
                                &cfg,
                                listener,
                                ClusterRunOptions::default(),
                            )
                        }
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &ref_cfg);
                results.push((is_fast, nid, rc, txt));
            }
        }
        results
    };

    let n0 = find_int_owned_by(3, 0, 0, &[]);
    let n1 = find_int_owned_by(3, 1, 1, &[n0]);
    let n2 = find_int_owned_by(3, 2, 2, &[n0, n1]);

    // Bug 1 (Cluster HIR & FAST): non-Init short-circuits Inv2 after Inv1=FALSE under -continue -> rc=0; Init evaluates Inv2 -> rc=75
    let b1_noninit_src = format!(
        "---- MODULE Iter19ClB1NonInit ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0}\nNext == (x = {n0} /\\ x' = {n1}) \\/ (x = {n1} /\\ x' = {n1})\nInv1 == x = {n0}\nInv2 == x = {n0} \\/ (1 \\div 0 = 0)\n====\n"
    );
    let b1_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv1\nINVARIANT Inv2\n";
    for (is_fast, nid, rc, txt) in run_3node(
        "Iter19ClB1NonInit",
        &b1_noninit_src,
        b1_cfg,
        &|_, _, cfg| {
            cfg.continue_on_error = true;
        },
    ) {
        assert_eq!(rc, 0, "Iter19ClB1NonInit fast={is_fast} node {nid}:\n{txt}");
        assert!(
            !txt.contains("division by zero"),
            "Iter19ClB1NonInit fast={is_fast} node {nid}:\n{txt}"
        );
    }

    let b1_init_src = format!(
        "---- MODULE Iter19ClB1Init ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0}\nNext == x' = x\nInv1 == x /= {n0}\nInv2 == 1 \\div 0 = 0\n====\n"
    );
    for (is_fast, nid, rc, txt) in
        run_3node("Iter19ClB1Init", &b1_init_src, b1_cfg, &|_, _, cfg| {
            cfg.continue_on_error = true;
        })
    {
        assert_eq!(rc, 75, "Iter19ClB1Init fast={is_fast} node {nid}:\n{txt}");
    }

    // Bug 3 (Cluster -dfid, -checkpoint, -recover, -cleanup)
    let b3_dfid_src = "---- MODULE Iter19ClB3Dfid ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' \\in 1..3) \\/ (x /= 0 /\\ x' = x + 10)\nInv == x = 0 \\/ x = 1 \\/ (x = 2 /\\ ({1} \\in {2, 3}))\n====\n";
    let b3_dfid_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    for (is_fast, nid, rc, txt) in
        run_3node("Iter19ClB3Dfid", b3_dfid_src, b3_dfid_cfg, &|_, _, cfg| {
            cfg.dfid_max = Some(4);
            cfg.continue_on_error = true;
        })
    {
        assert_eq!(rc, 255, "Iter19ClB3Dfid fast={is_fast} node {nid}:\n{txt}");
        assert!(
            !txt.contains("Error: Invariant Inv is violated."),
            "Iter19ClB3Dfid fast={is_fast} node {nid} unexpected Inv msg:\n{txt}"
        );
    }

    // Cluster clean -checkpoint 0 -> -recover -> -cleanup across 3 nodes
    let b3_chk_src = format!(
        "---- MODULE Iter19ClB3Chk ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0}\nNext == (x = {n0} /\\ x' \\in {{{n1}, {n2}}}) \\/ (x /= {n0} /\\ x' = x)\nInv == x \\in {{{n0}, {n1}, {n2}}}\n====\n"
    );
    let chk_shared = dir.join("cl_chk_shared");
    for (is_fast, nid, rc, txt) in
        run_3node("Iter19ClB3Chk", &b3_chk_src, b3_dfid_cfg, &|_, _, cfg| {
            cfg.checkpoint_mins = Some(0);
            cfg.metadir = Some(chk_shared.clone());
        })
    {
        assert_eq!(rc, 0, "Iter19ClB3Chk fast={is_fast} node {nid}:\n{txt}");
        assert!(
            txt.contains("3 distinct states found"),
            "Iter19ClB3Chk fast={is_fast} node {nid}:\n{txt}"
        );
    }
    let cl_chk_subdir = std::fs::read_dir(&chk_shared)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.join("vars.chkpt").is_file())
        .expect("3-node clean checkpoint must write vars.chkpt");
    let b3_rec_src = b3_chk_src.replace("Iter19ClB3Chk", "Iter19ClB3Rec");
    for (is_fast, nid, rc, txt) in
        run_3node("Iter19ClB3Rec", &b3_rec_src, b3_dfid_cfg, &|_, _, cfg| {
            cfg.recover_dir = Some(cl_chk_subdir.clone());
        })
    {
        assert_eq!(rc, 0, "Iter19ClB3Rec fast={is_fast} node {nid}:\n{txt}");
        assert!(
            txt.contains("3 distinct states found"),
            "Iter19ClB3Rec fast={is_fast} node {nid}:\n{txt}"
        );
    }
    // -cleanup removes checkpoint dir on clean completion
    let chk_cleanup = dir.join("cl_chk_cleanup");
    let b3_cleanup_src = b3_chk_src.replace("Iter19ClB3Chk", "Iter19ClB3Cleanup");
    for (is_fast, nid, rc, txt) in run_3node(
        "Iter19ClB3Cleanup",
        &b3_cleanup_src,
        b3_dfid_cfg,
        &|_, _, cfg| {
            cfg.checkpoint_mins = Some(0);
            cfg.cleanup = true;
            cfg.metadir = Some(chk_cleanup.clone());
        },
    ) {
        assert_eq!(rc, 0, "Iter19ClB3Cleanup fast={is_fast} node {nid}:\n{txt}");
    }
    let has_cleanup_chkpt = std::fs::read_dir(&chk_cleanup)
        .is_ok_and(|mut it| it.any(|e| e.is_ok_and(|d| d.path().join("vars.chkpt").is_file())));
    assert!(
        !has_cleanup_chkpt,
        "3-node -cleanup must remove checkpoint on success"
    );

    // Cluster M_fail empty frontier must NOT create vars.chkpt
    let b3_mfail_src = format!(
        "---- MODULE Iter19ClB3MFail ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0}\nNext == x = {n0} /\\ x' = {n1}\nInv == x = {n0}\n====\n"
    );
    let mfail_meta = dir.join("cl_mfail_meta");
    for (is_fast, nid, rc, txt) in run_3node(
        "Iter19ClB3MFail",
        &b3_mfail_src,
        b3_dfid_cfg,
        &|_, _, cfg| {
            cfg.checkpoint_mins = Some(0);
            cfg.metadir = Some(mfail_meta.clone());
        },
    ) {
        assert_eq!(rc, 12, "Iter19ClB3MFail fast={is_fast} node {nid}:\n{txt}");
    }
    let has_mfail_chkpt = std::fs::read_dir(&mfail_meta)
        .is_ok_and(|mut it| it.any(|e| e.is_ok_and(|d| d.path().join("vars.chkpt").is_file())));
    assert!(
        !has_mfail_chkpt,
        "3-node M_fail empty-frontier must not create vars.chkpt"
    );

    // Bug 4 (Cluster HIR & FAST -generateSpecTE race-free + SetPred/LazyFunc + SYMMETRY)
    let b4_src = "---- MODULE Iter19ClB4SpecTE ----\nEXTENDS Integers, TLC\nCONSTANT S, m1\nVARIABLES x, s, f\nSym == Permutations(S)\nInit == x = m1 /\\ s = {k \\in 1..5000000 : k > 0} /\\ f = [k \\in 1..5000000 |-> k]\nNext == x' = m1 /\\ s' = s /\\ f' = f\nInv == x /= m1\n====\n";
    let b4_cfg = "CONSTANTS\n    S = {m1, m2}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    for (is_fast, nid, rc, txt) in run_3node("Iter19ClB4SpecTE", b4_src, b4_cfg, &|_, _, cfg| {
        cfg.generate_spec_te = Some(SpecTeConfig { nomonolith: false });
    }) {
        assert_eq!(rc, 12, "Iter19ClB4SpecTE fast={is_fast} node {nid}:\n{txt}");
    }
    let te_tla = std::fs::read_to_string(dir.join("SpecTE.tla")).unwrap();
    let te_cfg = std::fs::read_to_string(dir.join("SpecTE.cfg")).unwrap();
    assert!(!te_tla.contains("<set filter>"), "SpecTE.tla:\n{te_tla}");
    assert!(!te_tla.contains("[<lazy function"), "SpecTE.tla:\n{te_tla}");
    assert!(te_tla.contains("1..5000000"), "SpecTE.tla:\n{te_tla}");
    assert!(te_cfg.contains("SYMMETRY Sym"), "SpecTE.cfg:\n{te_cfg}");

    // Bug 5 (Cluster HIR & FAST -dump dot across remote owners)
    let b5_src = format!(
        "---- MODULE Iter19ClB5Dump ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {n0}\nNext == x = {n0} /\\ x' \\in {{{n1}, {n2}}}\nInv == x = {n0}\n====\n"
    );
    let dot_hir = dir.join("cl_b5_hir.dot");
    let dot_fast = dir.join("cl_b5_fast.dot");
    for (is_fast, nid, rc, txt) in
        run_3node("Iter19ClB5Dump", &b5_src, b3_dfid_cfg, &|fast, _, cfg| {
            cfg.dump = Some(DumpConfig {
                path: if fast {
                    dot_fast.clone()
                } else {
                    dot_hir.clone()
                },
                is_dot: true,
                action_labels: false,
                colorize: false,
                snapshot: false,
            });
        })
    {
        assert_eq!(rc, 12, "Iter19ClB5Dump fast={is_fast} node {nid}:\n{txt}");
    }
    for (tag, dot_p) in [("HIR", &dot_hir), ("FAST", &dot_fast)] {
        let cl_dot = std::fs::read_to_string(dot_p).unwrap();
        assert!(
            cl_dot.contains(&format!("x = {n0}"))
                && (cl_dot.contains(&format!("x = {n1}")) || cl_dot.contains(&format!("x = {n2}")))
                && cl_dot.contains("->"),
            "Cluster {tag} -dump dot missing failing child node or edge:\n{cl_dot}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter19b_cluster_chkpt_popped_and_dfid_act_prop() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Iter19bFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for Iter19bFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for Iter19bFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir =
        std::env::temp_dir().join(format!("eistla_cluster_f6_iter19b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let run_3node = |name: &str,
                     src: &str,
                     cfg_src: &str,
                     tweak: &(dyn Fn(bool, usize, &mut RunConfig) + Sync)|
     -> Vec<(bool, usize, i32, String)> {
        let model = m4_2_load_inline_model(&dir, name, src, cfg_src);
        let (ev, ctx) = make_eval_ctx(&model);
        let mut ref_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: false,
            work_dir: model.specs_dir.clone(),
            config_path: model.config_path.clone(),
            root_module: model.root_module.clone(),
            ..RunConfig::default()
        };
        tweak(false, 0, &mut ref_cfg);
        let mut results = Vec::new();
        for is_fast in [false, true] {
            let (listeners, addrs) = bind_ephemeral_listeners(3);
            let outs = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(3);
                for (node_id, listener) in listeners.into_iter().enumerate() {
                    let addrs_c = addrs.clone();
                    let model_c = model.clone();
                    handles.push(scope.spawn(move || {
                        let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                        let mut cfg = RunConfig {
                            mode: RunMode::Check,
                            workers: 1,
                            seed: 1,
                            fp_index: 1,
                            check_deadlock: false,
                            cluster: Some(ClusterConfig {
                                nodes: addrs_c,
                                node_id,
                                batch_size: 2,
                            }),
                            work_dir: model_c.specs_dir.clone(),
                            config_path: model_c.config_path.clone(),
                            root_module: model_c.root_module.clone(),
                            ..RunConfig::default()
                        };
                        tweak(is_fast, node_id, &mut cfg);
                        if is_fast {
                            let fe = Iter19bFastEval {
                                hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                            };
                            run_fast_cluster_with_listener(
                                &fe,
                                &fe,
                                &ctx_n,
                                &cfg,
                                listener,
                                ClusterRunOptions::default(),
                            )
                        } else {
                            run_cluster_with_listener(
                                &ev_n,
                                &ctx_n,
                                &cfg,
                                listener,
                                ClusterRunOptions::default(),
                            )
                        }
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (nid, out) in outs.iter().enumerate() {
                let (rc, txt) = format_outcome_and_exit_code(out, &ev, &ctx, &ref_cfg);
                results.push((is_fast, nid, rc, txt));
            }
        }
        results
    };

    // Finding 2: ClRec (1..20 -> 101..120, Safe == x /= 101) preserves popped-but-aborted
    // and remote-violating states across checkpoint -> -continue -recover (41 distinct states).
    let clrec_src = "---- MODULE Iter19bClRec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' \\in 1..20) \\/ (x \\in 1..20 /\\ x' = x + 100)\nSafe == x /= 101\n====\n";
    let clrec_cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    for is_fast in [false, true] {
        let tag = if is_fast { "fast" } else { "hir" };
        let meta = dir.join(format!("clrec_meta_{tag}"));
        std::fs::create_dir_all(&meta).unwrap();
        let mod_name = format!("Iter19bClRec_{tag}");
        let src = clrec_src.replace("Iter19bClRec", &mod_name);
        let model = m4_2_load_inline_model(&dir, &mod_name, &src, clrec_cfg);
        let (ev, ctx) = make_eval_ctx(&model);
        let ref_cfg = RunConfig::default();
        let run_once =
            |recover_dir: Option<std::path::PathBuf>, cont: bool| -> Vec<(i32, String)> {
                let (listeners, addrs) = bind_ephemeral_listeners(3);
                let outs = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(3);
                    for (node_id, listener) in listeners.into_iter().enumerate() {
                        let addrs_c = addrs.clone();
                        let model_c = model.clone();
                        let meta_c = meta.clone();
                        let rec_c = recover_dir.clone();
                        handles.push(scope.spawn(move || {
                            let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                            let cfg = RunConfig {
                                mode: RunMode::Check,
                                workers: 1,
                                seed: 1,
                                fp_index: 1,
                                check_deadlock: false,
                                continue_on_error: cont,
                                metadir: Some(meta_c),
                                checkpoint_mins: rec_c.is_none().then_some(1),
                                recover_dir: rec_c,
                                cluster: Some(ClusterConfig {
                                    nodes: addrs_c,
                                    node_id,
                                    batch_size: 2,
                                }),
                                work_dir: model_c.specs_dir.clone(),
                                config_path: model_c.config_path.clone(),
                                root_module: model_c.root_module.clone(),
                                ..RunConfig::default()
                            };
                            if is_fast {
                                let fe = Iter19bFastEval {
                                    hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                                };
                                run_fast_cluster_with_listener(
                                    &fe,
                                    &fe,
                                    &ctx_n,
                                    &cfg,
                                    listener,
                                    ClusterRunOptions::default(),
                                )
                            } else {
                                run_cluster_with_listener(
                                    &ev_n,
                                    &ctx_n,
                                    &cfg,
                                    listener,
                                    ClusterRunOptions::default(),
                                )
                            }
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap())
                        .collect::<Vec<_>>()
                });
                outs.iter()
                    .map(|o| format_outcome_and_exit_code(o, &ev, &ctx, &ref_cfg))
                    .collect()
            };
        let r1 = run_once(None, false);
        for (nid, (rc, txt)) in r1.iter().enumerate() {
            assert_eq!(*rc, 12, "ClRec {tag} node {nid} chkpt rc1:\n{txt}");
        }
        let chk_dir = std::fs::read_dir(&meta)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.join("vars.chkpt").is_file())
            .expect("ClRec cluster violation must write vars.chkpt");
        let r2 = run_once(Some(chk_dir), true);
        for (nid, (rc, txt)) in r2.iter().enumerate() {
            assert_eq!(*rc, 0, "ClRec {tag} node {nid} recover rc2:\n{txt}");
            if nid == 0 {
                assert!(
                    txt.contains("41 distinct states found"),
                    "ClRec {tag} lost states on recovery:\n{txt}"
                );
            }
        }
    }

    // Finding 4: Cluster -dfid 4 -continue checks ActionProperty while holding pending_inv_err.
    let d3_src = "---- MODULE Iter19bClD3 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' \\in 1..3\nInv == x /= 1 \\/ ({1} \\in {2, 3})\nProp == [][x' /= 2]_x\n====\n";
    let d3_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Prop\n";
    for (is_fast, nid, rc, txt) in run_3node("Iter19bClD3", d3_src, d3_cfg, &|_, _, cfg| {
        cfg.dfid_max = Some(4);
        cfg.continue_on_error = true;
    }) {
        assert_eq!(rc, 255, "Iter19bClD3 fast={is_fast} node {nid}:\n{txt}");
    }

    // Iter19c: -dfid 4 -continue checks ActionProperty even when transition is pruned by CONSTRAINT.
    let constraint_src = "---- MODULE Iter19cClD3Constraint ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' \\in 1..3\nInv == x /= 1 \\/ ({1} \\in {2, 3})\nC == x /= 2\nProp == [][x' /= 2]_x\n====\n";
    let constraint_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C\nPROPERTY Prop\n";
    for (is_fast, nid, rc, txt) in run_3node(
        "Iter19cClD3Constraint",
        constraint_src,
        constraint_cfg,
        &|_, _, cfg| {
            cfg.dfid_max = Some(4);
            cfg.continue_on_error = true;
        },
    ) {
        assert_eq!(
            rc, 255,
            "Iter19cClD3Constraint (-continue) fast={is_fast} node {nid}:\n{txt}"
        );
    }
    let constraint_nocont_src = "---- MODULE Iter19cClD3ConstraintNoCont ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' \\in 1..3\nInv == x /= 1 \\/ ({1} \\in {2, 3})\nC == x /= 2\nProp == [][x' /= 2]_x\n====\n";
    for (is_fast, nid, rc, txt) in run_3node(
        "Iter19cClD3ConstraintNoCont",
        constraint_nocont_src,
        constraint_cfg,
        &|_, _, cfg| {
            cfg.dfid_max = Some(4);
            cfg.continue_on_error = false;
        },
    ) {
        assert_eq!(
            rc, 13,
            "Iter19cClD3Constraint (no -continue) fast={is_fast} node {nid}:\n{txt}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter19d_clrec20_checkpoint_recover_no_state_loss() {
    use eistla_cluster::run_fast_cluster_with_listener;
    use eistla_ir::{AVal, Bump, EvalResult, OpId, StrId};
    use eistla_runtime::cli::format_outcome_and_exit_code;
    use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, StateCache};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Iter19dFastEval {
        hir: HirEvaluator,
    }
    impl SpecEvaluator for Iter19dFastEval {
        fn spec(&self) -> &CompiledSpec {
            self.hir.spec()
        }
        fn eval_op(
            &self,
            ctx: &dyn EvalContext,
            op: OpId,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
            args: &[Value],
        ) -> EvalResult<Value> {
            self.hir.eval_op(ctx, op, state, next, in_prime, args)
        }
        fn eval_hir(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            self.hir.eval_hir(ctx, expr, state, next, in_prime)
        }
        fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
            self.hir.eval_assume(ctx, idx)
        }
        fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
            self.hir.generate_init(ctx, init_op)
        }
        fn generate_next(
            &self,
            ctx: &dyn EvalContext,
            next_op: OpId,
            state: &State,
        ) -> EvalResult<Vec<Transition>> {
            self.hir.generate_next(ctx, next_op, state)
        }
        fn check_enabled(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
        ) -> EvalResult<bool> {
            self.hir.check_enabled(ctx, expr, state)
        }
        fn eval_action_bool(
            &self,
            ctx: &dyn EvalContext,
            expr: &HirExpr,
            state: &State,
            next_state: &State,
        ) -> EvalResult<bool> {
            self.hir.eval_action_bool(ctx, expr, state, next_state)
        }
    }
    impl FastSpecEvaluator for Iter19dFastEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (0, 0, 0)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.hir.generate_init(ctx.runtime(), init_op)? {
                let mut row = Vec::with_capacity(st.0.len());
                for v in &st.0 {
                    row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                }
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.hir
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op_id: OpId,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let sv = state
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let nv = next.map(|s| {
                s.iter()
                    .map(|v| Some(v.to_value(ctx.shapes())))
                    .collect::<Vec<_>>()
            });
            let av = args
                .iter()
                .map(|v| v.to_value(ctx.shapes()))
                .collect::<Vec<_>>();
            let out = self
                .hir
                .eval_op(ctx.runtime(), op_id, &sv, nv.as_deref(), in_prime, &av)?;
            AVal::from_value(&out, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &HirExpr,
            state: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = state.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .hir
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.hir.eval_assume(ctx.runtime(), idx)
        }
        fn eval_box_action_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
            _next: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
        fn eval_box_inv_compiled<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            _op: OpId,
            _sub_idx: u16,
            _cur: &[AVal<'a>],
        ) -> Option<EvalResult<AVal<'a>>> {
            None
        }
    }

    let dir =
        std::env::temp_dir().join(format!("eistla_cluster_f6_iter19d_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let src_tpl = "---- MODULE Iter19dClRec20 ----\nEXTENDS Integers\nVARIABLE x\nInit == x \\in 1..20\nNext == x <= 20 /\\ x' = x + 100\nSafe == x /= 101\n====\n";
    let cfg_src = "INIT Init\nNEXT Next\nINVARIANT Safe\n";

    for is_fast in [false, true] {
        let tag = if is_fast { "fast" } else { "hir" };
        for trial in 0..3usize {
            let meta = dir.join(format!("meta_{tag}_{trial}"));
            std::fs::create_dir_all(&meta).unwrap();
            let mod_name = format!("Iter19dClRec20_{tag}_{trial}");
            let src = src_tpl.replace("Iter19dClRec20", &mod_name);
            let model = m4_2_load_inline_model(&dir, &mod_name, &src, cfg_src);
            let (ev, ctx) = make_eval_ctx(&model);
            let ref_cfg = RunConfig::default();

            let run_once =
                |recover_dir: Option<std::path::PathBuf>, cont: bool| -> Vec<(i32, String)> {
                    let (listeners, addrs) = bind_ephemeral_listeners(3);
                    let outs = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(3);
                        for (node_id, listener) in listeners.into_iter().enumerate() {
                            let addrs_c = addrs.clone();
                            let model_c = model.clone();
                            let meta_c = meta.clone();
                            let rec_c = recover_dir.clone();
                            handles.push(scope.spawn(move || {
                                let (ev_n, ctx_n) = make_eval_ctx(&model_c);
                                let cfg = RunConfig {
                                    mode: RunMode::Check,
                                    workers: 1,
                                    seed: 1,
                                    fp_index: 1,
                                    check_deadlock: false,
                                    continue_on_error: cont,
                                    metadir: Some(meta_c),
                                    checkpoint_mins: rec_c.is_none().then_some(1),
                                    recover_dir: rec_c,
                                    cluster: Some(ClusterConfig {
                                        nodes: addrs_c,
                                        node_id,
                                        batch_size: 2,
                                    }),
                                    work_dir: model_c.specs_dir.clone(),
                                    config_path: model_c.config_path.clone(),
                                    root_module: model_c.root_module.clone(),
                                    ..RunConfig::default()
                                };
                                if is_fast {
                                    let fe = Iter19dFastEval {
                                        hir: HirEvaluator::new(Arc::clone(&model_c.spec)),
                                    };
                                    run_fast_cluster_with_listener(
                                        &fe,
                                        &fe,
                                        &ctx_n,
                                        &cfg,
                                        listener,
                                        ClusterRunOptions::default(),
                                    )
                                } else {
                                    run_cluster_with_listener(
                                        &ev_n,
                                        &ctx_n,
                                        &cfg,
                                        listener,
                                        ClusterRunOptions::default(),
                                    )
                                }
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .collect::<Vec<_>>()
                    });
                    outs.iter()
                        .map(|o| format_outcome_and_exit_code(o, &ev, &ctx, &ref_cfg))
                        .collect()
                };

            let r1 = run_once(None, false);
            for (nid, (rc, txt)) in r1.iter().enumerate() {
                assert_eq!(
                    *rc, 12,
                    "ClRec20 {tag} trial {trial} node {nid} chkpt rc1:\n{txt}"
                );
            }
            let chk_dir = std::fs::read_dir(&meta)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.join("vars.chkpt").is_file())
                .expect("ClRec20 cluster violation must write vars.chkpt");
            let r2 = run_once(Some(chk_dir), true);
            for (nid, (rc, txt)) in r2.iter().enumerate() {
                assert_eq!(
                    *rc, 0,
                    "ClRec20 {tag} trial {trial} node {nid} recover rc2:\n{txt}"
                );
                if nid == 0 {
                    assert!(
                        txt.contains("40 distinct states found"),
                        "ClRec20 {tag} trial {trial} lost states on recovery:\n{txt}"
                    );
                }
            }
        }
    }
}
