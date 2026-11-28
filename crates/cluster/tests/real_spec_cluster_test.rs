//! Multi-node TCP loopback integration tests on real `examples/*.tla` + `examples/*.cfg` models.
//!
//! Proves that `eistla_cluster` (1, 3, and 4 nodes on ephemeral loopback sockets)
//! matches single-node `eistla_runtime::run_bfs` in `distinct_states`, detected
//! violation/deadlock, and trace validity on real `Consensus` and `StorageMini` models.

use std::cell::RefCell;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eistla_cluster::{ClusterRunOptions, run_cluster_with_listener};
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
        workers: 2,
        seed: 1,
        fp_index: 0,
        check_deadlock,
        tool_mode: false,
        lncheck: String::new(),
        cluster: None,
        work_dir: model.specs_dir.clone(),
        config_path: model.config_path.clone(),
        root_module: model.root_module.clone(),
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
    let (listeners, addrs) = bind_ephemeral_listeners(nodes);
    let opts = ClusterRunOptions::default();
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
            };
            handles.push(scope.spawn(move || {
                let (eval, ctx) = make_eval_ctx(model);
                run_cluster_with_listener(&eval, &ctx, &cfg, listener, opts)
            }));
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
            },
        ],
        assumes: vec![AssumeDef {
            name: Some("PositiveAssume".to_owned()),
            expr: HirExpr::Bool(true),
            span: Span::default(),
        }],
        extern_modules: Vec::new(),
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
            HirExpr::And(vec![HirExpr::Bool(false), box_stutter(stutter)], sp),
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
    ];
    Arc::new(CompiledSpec {
        root_module: "R14Cluster".to_owned(),
        module_names: vec!["R14Cluster".to_owned()],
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
            "The initial predicate cannot be a constant",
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
