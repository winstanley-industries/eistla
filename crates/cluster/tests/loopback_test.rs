//! Multi-node TCP loopback integration tests for `eistla_cluster`.

use std::collections::HashMap;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use eistla_cluster::{ClusterRunOptions, run_cluster, run_cluster_with_listener};
use eistla_ir::{
    AssumeDef, BinOp, BuiltinSet, CfgFile, CheckOutcome, ClusterConfig, CompiledSpec, EvalContext,
    EvalError, EvalErrorKind, EvalResult, HirExpr, InternTable, LazySet, ModuleId, OpBody, OpDef,
    OpId, OpLevel, Perm, RunConfig, RunMode, Span, SpecEvaluator, State, Transition, Value,
    VarDecl, VarId, Violation, classify_cfg_checks, eval_box_action_check,
};

#[derive(Clone)]
struct MockEvalContext {
    intern: Arc<InternTable>,
    cfg: CfgFile,
    perms: Vec<Perm>,
}

impl MockEvalContext {
    fn new(intern: Arc<InternTable>, cfg: CfgFile) -> Self {
        Self {
            intern,
            cfg,
            perms: Vec::new(),
        }
    }

    fn with_perms(mut self, perms: Vec<Perm>) -> Self {
        self.perms = perms;
        self
    }
}

impl EvalContext for MockEvalContext {
    fn intern(&self) -> &InternTable {
        &self.intern
    }

    fn cfg(&self) -> &CfgFile {
        &self.cfg
    }

    fn resolve_op(&self, op: OpId) -> OpId {
        op
    }

    fn const_value(&self, _cid: eistla_ir::ConstId) -> Option<&Value> {
        None
    }

    fn extern_value(&self, _eid: eistla_ir::ExternId) -> Option<&Value> {
        None
    }

    fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
        None
    }

    fn symmetry_perms(&self) -> &[Perm] {
        &self.perms
    }

    fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
        if self.perms.is_empty() {
            return state.fingerprint128();
        }
        let mut best = state.fingerprint128()?;
        for perm in &self.perms {
            let permuted = State(
                state
                    .0
                    .iter()
                    .map(|v| v.permute(perm))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            best = best.min(permuted.fingerprint128()?);
        }
        Ok(best)
    }

    fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value> {
        items.first().cloned().ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "empty set".to_owned(),
                },
                span,
            )
        })
    }
}

#[derive(Clone)]
enum MockKind {
    Grid {
        max_x: i64,
        max_y: i64,
        wrap: bool,
        tag_str: eistla_ir::StrId,
    },
    Counter {
        max_n: i64,
        wrap: bool,
        shortcut_to: Option<(i64, i64)>,
        assert_at: Option<i64>,
    },
    Symmetry {
        atoms: Vec<eistla_ir::AtomId>,
        bad_pair: Option<(eistla_ir::AtomId, i64)>,
    },
    DynamicStrings {
        intern: Arc<InternTable>,
        max_n: i64,
        reverse_intern_order: bool,
        violate_at: Option<i64>,
        join_barrier: Option<(Arc<AtomicBool>, Arc<Barrier>)>,
    },
    InfiniteNext {
        trigger_at: i64,
    },
    DeepUnencodableNext {
        trigger_at: i64,
    },
    DeepOwnedNext {
        deep_tag: i64,
        fail_tag: i64,
    },
    DynamicLazySet {
        intern: Arc<InternTable>,
        reverse_intern_order: bool,
    },
}

struct MockEvaluator {
    spec: CompiledSpec,
    kind: MockKind,
    assumes: Vec<EvalResult<bool>>,
    inv_limit: Option<i64>,
    assert_in_inv_at: Option<i64>,
    init_override: Option<Vec<State>>,
    op_ids: HashMap<String, OpId>,
    expand_calls: Option<Arc<AtomicUsize>>,
}

impl MockEvaluator {
    fn new(kind: MockKind, num_vars: usize) -> Self {
        let mut vars = Vec::with_capacity(num_vars);
        for idx in 0..num_vars {
            let name = match idx {
                0 => "x".to_owned(),
                1 => "y".to_owned(),
                _ => format!("v{idx}"),
            };
            vars.push(VarDecl {
                id: VarId(u16::try_from(idx).unwrap()),
                name,
                span: Span::new(ModuleId(0), 1, 1, 1, 10),
            });
        }
        let spec = CompiledSpec {
            root_module: "MockSpec".to_owned(),
            module_names: vec!["MockSpec".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars,
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        Self {
            spec,
            kind,
            assumes: Vec::new(),
            inv_limit: None,
            assert_in_inv_at: None,
            init_override: None,
            op_ids: HashMap::new(),
            expand_calls: None,
        }
    }

    fn with_expand_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.expand_calls = Some(counter);
        self
    }

    fn add_op(&mut self, name: &str, level: OpLevel, body: HirExpr) -> OpId {
        let id = OpId(u16::try_from(self.spec.ops.len()).unwrap());
        self.spec.ops.push(OpDef {
            id,
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: Span::new(
                ModuleId(0),
                10 + u32::from(id.0),
                1,
                10 + u32::from(id.0),
                20,
            ),
            body: OpBody::Expr(body),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        self.op_ids.insert(name.to_owned(), id);
        id
    }

    fn setup_standard_ops(&mut self) {
        let init_id = self.add_op("Init", OpLevel::State, HirExpr::Bool(true));
        let next_id = self.add_op("Next", OpLevel::Action, HirExpr::Bool(true));
        let vars_expr = HirExpr::StateVar {
            var: VarId(0),
            span: Span::default(),
        };
        let spec_body = HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: init_id,
                    args: Vec::new(),
                    span: Span::default(),
                },
                HirExpr::BoxAction {
                    action: Box::new(HirExpr::OpCall {
                        op: next_id,
                        args: Vec::new(),
                        span: Span::default(),
                    }),
                    vars: Box::new(vars_expr.clone()),
                    span: Span::default(),
                },
            ],
            Span::default(),
        );
        let spec_id = self.add_op("Spec", OpLevel::Temporal, spec_body);
        self.spec.default_init = Some(init_id);
        self.spec.default_next = Some(next_id);
        self.spec.default_spec = Some(spec_id);

        let _inv = self.add_op("TypeOK", OpLevel::State, HirExpr::Bool(true));
        let inv_lt = self.add_op("BelowLimit", OpLevel::State, HirExpr::Bool(true));
        let _box_inv = self.add_op(
            "AlwaysBelowLimit",
            OpLevel::Temporal,
            HirExpr::Always(
                Box::new(HirExpr::OpCall {
                    op: inv_lt,
                    args: Vec::new(),
                    span: Span::default(),
                }),
                Span::new(ModuleId(0), 40, 1, 40, 20),
            ),
        );
        let mono_act = self.add_op("MonotoneStep", OpLevel::Action, HirExpr::Bool(true));
        let _box_act = self.add_op(
            "Monotone",
            OpLevel::Temporal,
            HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: mono_act,
                    args: Vec::new(),
                    span: Span::default(),
                }),
                vars: Box::new(vars_expr),
                span: Span::new(ModuleId(0), 50, 1, 50, 25),
            },
        );
        let _init_prop = self.add_op(
            "StartsPositive",
            OpLevel::State,
            HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: Span::default(),
                }),
                rhs: Box::new(HirExpr::Int(0)),
                span: Span::default(),
            },
        );
        let _assert_inv = self.add_op("AssertInv", OpLevel::State, HirExpr::Bool(true));
        let _assert_init_prop = self.add_op(
            "AssertInitProp",
            OpLevel::State,
            HirExpr::Builtin {
                op: eistla_ir::BuiltinOp::Assert,
                args: vec![HirExpr::Bool(false)],
                span: Span::default(),
            },
        );
        let _bound_x = self.add_op("BoundX", OpLevel::State, HirExpr::Bool(true));
        let _forbid_jump = self.add_op("ForbidJump", OpLevel::Action, HirExpr::Bool(true));
    }

    fn state_x(state: &[Value]) -> i64 {
        match state.first() {
            Some(Value::Int(n)) => *n,
            _ => match state.get(1) {
                Some(Value::Int(n)) => *n,
                _ => 0,
            },
        }
    }
}

impl SpecEvaluator for MockEvaluator {
    fn spec(&self) -> &CompiledSpec {
        &self.spec
    }

    fn eval_op(
        &self,
        _ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        _in_prime: bool,
        _args: &[Value],
    ) -> EvalResult<Value> {
        let name = self.spec.op(op).name.as_str();
        match name {
            "TypeOK" => Ok(Value::Bool(true)),
            "BelowLimit" => {
                let limit = self.inv_limit.unwrap_or(i64::MAX);
                if let MockKind::Symmetry {
                    bad_pair: Some((bad_atom, bad_step)),
                    ..
                } = &self.kind
                    && state.len() >= 2
                    && state[0] == Value::Atom(*bad_atom)
                    && state[1] == Value::Int(*bad_step)
                {
                    return Ok(Value::Bool(false));
                }
                if let MockKind::DynamicStrings {
                    intern,
                    violate_at: Some(target),
                    ..
                } = &self.kind
                    && Self::state_x(state) >= *target
                    && let Some(dyn_beta) = intern.lookup_str("dyn_beta")
                    && state.get(1) == Some(&Value::Str(dyn_beta))
                {
                    return Ok(Value::Bool(false));
                }
                Ok(Value::Bool(Self::state_x(state) < limit))
            }
            "StartsPositive" => Ok(Value::Bool(Self::state_x(state) > 0)),
            "BoundX" => Ok(Value::Bool(Self::state_x(state) <= 2)),
            "ForbidJump" => {
                let cur = Self::state_x(state);
                let nxt = next_state
                    .and_then(|ns| ns.first())
                    .and_then(Option::as_ref)
                    .map_or(cur, |v| match v {
                        Value::Int(n) => *n,
                        _ => cur,
                    });
                Ok(Value::Bool((nxt - cur).abs() <= 1))
            }
            "AssertInv" => {
                if let Some(target) = self.assert_in_inv_at
                    && Self::state_x(state) >= target
                {
                    return Err(EvalError::new(
                        EvalErrorKind::AssertFailed {
                            message: format!("assert in inv at {}", Self::state_x(state)),
                        },
                        Span::default(),
                    ));
                }
                Ok(Value::Bool(true))
            }
            other => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("unexpected op {other}"),
                },
                Span::default(),
            )),
        }
    }

    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value> {
        match expr {
            HirExpr::Bool(b) => Ok(Value::Bool(*b)),
            HirExpr::Int(n) => Ok(Value::Int(*n)),
            HirExpr::StateVar { var, .. } => {
                if in_prime {
                    Ok(next_state
                        .and_then(|ns| ns.get(usize::from(var.0)))
                        .and_then(Option::as_ref)
                        .cloned()
                        .unwrap_or_else(|| state[usize::from(var.0)].clone()))
                } else {
                    Ok(state[usize::from(var.0)].clone())
                }
            }
            HirExpr::BinOp {
                op: BinOp::Gt,
                lhs,
                rhs,
                ..
            } => {
                let l = self.eval_hir(ctx, lhs, state, next_state, in_prime)?;
                let r = self.eval_hir(ctx, rhs, state, next_state, in_prime)?;
                match (l, r) {
                    (Value::Int(a), Value::Int(b)) => Ok(Value::Bool(a > b)),
                    _ => Ok(Value::Bool(false)),
                }
            }
            HirExpr::Builtin {
                op: eistla_ir::BuiltinOp::Assert,
                ..
            } => Err(EvalError::new(
                EvalErrorKind::AssertFailed {
                    message: "assert in init prop".to_owned(),
                },
                Span::default(),
            )),
            HirExpr::OpCall { op, .. } => self.eval_op(ctx, *op, state, next_state, in_prime, &[]),
            _ => Ok(Value::Bool(true)),
        }
    }

    fn eval_assume(&self, _ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
        self.assumes[idx].clone()
    }

    fn generate_init(&self, _ctx: &dyn EvalContext, _init_op: OpId) -> EvalResult<Vec<State>> {
        if let Some(custom) = &self.init_override {
            return Ok(custom.clone());
        }
        match &self.kind {
            MockKind::Grid { tag_str, .. } => {
                let rec = Value::make_record(vec![(*tag_str, Value::Int(0))]);
                let set = Value::make_set(vec![Value::Int(0), Value::Int(1)], Span::default())?;
                Ok(vec![State(Box::new([
                    Value::Int(0),
                    Value::Int(0),
                    rec,
                    set,
                ]))])
            }
            MockKind::Counter { .. } | MockKind::InfiniteNext { .. } => {
                Ok(vec![State(Box::new([Value::Int(0)]))])
            }
            MockKind::DeepUnencodableNext { .. } => Ok(vec![State(Box::new([
                Value::Int(0),
                Value::Seq(Arc::from([])),
            ]))]),
            MockKind::DeepOwnedNext { .. } => {
                Ok(vec![State(Box::new([Value::Int(0), Value::Int(0)]))])
            }
            MockKind::Symmetry { atoms, .. } => Ok(atoms
                .iter()
                .map(|a| State(Box::new([Value::Atom(*a), Value::Int(0)])))
                .collect()),
            MockKind::DynamicStrings {
                intern,
                max_n,
                reverse_intern_order,
                ..
            } => {
                let static_tag = pick_node1_static_tag(intern);
                if *max_n < 0 {
                    Ok((*max_n..0)
                        .map(|branch| {
                            State(Box::new([
                                Value::Int(branch),
                                Value::Str(static_tag),
                                Value::AtomSet(0),
                                Value::make_record(vec![]),
                            ]))
                        })
                        .collect())
                } else {
                    let _ = intern_dynamic_strings(intern, *reverse_intern_order);
                    Ok(vec![State(Box::new([
                        Value::Int(0),
                        Value::Str(static_tag),
                        Value::AtomSet(0),
                        Value::make_record(vec![]),
                    ]))])
                }
            }
            MockKind::DynamicLazySet {
                intern,
                reverse_intern_order,
            } => {
                let (s_alpha, s_beta, s_k1, s_k2) =
                    intern_dynamic_strings(intern, *reverse_intern_order);
                let empty_rec_set = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
                    (s_k1, Value::AtomSet(0)),
                    (
                        s_k2,
                        Value::make_set(vec![Value::Str(s_alpha)], Span::default())?,
                    ),
                ]))));
                let inner_set = Value::make_set(
                    vec![Value::Str(s_alpha), Value::Str(s_beta)],
                    Span::default(),
                )?;
                let nested_set = Value::Set(Arc::from([Value::LazySet(Arc::new(
                    LazySet::Subset(inner_set),
                ))]));
                Ok(vec![State(Box::new([
                    Value::Int(0),
                    empty_rec_set,
                    nested_set,
                ]))])
            }
        }
    }

    fn generate_next(
        &self,
        _ctx: &dyn EvalContext,
        _next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        if let Some(counter) = &self.expand_calls {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        match &self.kind {
            MockKind::Grid {
                max_x,
                max_y,
                wrap,
                tag_str,
            } => Ok(next_grid(state, *max_x, *max_y, *wrap, *tag_str)),
            MockKind::Counter {
                max_n,
                wrap,
                shortcut_to,
                assert_at,
            } => next_counter(state, *max_n, *wrap, *shortcut_to, *assert_at),
            MockKind::Symmetry { atoms, .. } => Ok(next_symmetry(state, atoms)),
            MockKind::DynamicStrings {
                intern,
                max_n,
                reverse_intern_order,
                join_barrier,
                ..
            } => next_dynamic_strings(
                state,
                intern,
                *max_n,
                *reverse_intern_order,
                join_barrier.as_ref(),
            ),
            MockKind::InfiniteNext { trigger_at } => Ok(next_infinite(state, *trigger_at)),
            MockKind::DeepUnencodableNext { trigger_at } => {
                Ok(next_deep_unencodable(state, *trigger_at))
            }
            MockKind::DeepOwnedNext { deep_tag, fail_tag } => {
                Ok(next_deep_owned(state, *deep_tag, *fail_tag))
            }
            MockKind::DynamicLazySet {
                intern,
                reverse_intern_order,
            } => next_dynamic_lazy_set(state, intern, *reverse_intern_order),
        }
    }

    fn check_enabled(
        &self,
        _ctx: &dyn EvalContext,
        _expr: &HirExpr,
        _state: &State,
    ) -> EvalResult<bool> {
        Ok(true)
    }

    fn eval_action_bool(
        &self,
        _ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool> {
        if let HirExpr::OpCall { op, .. } = expr
            && self.spec.op(*op).name == "MonotoneStep"
        {
            return Ok(Self::state_x(&next_state.0) >= Self::state_x(&state.0));
        }
        Ok(true)
    }
}

fn next_grid(
    state: &State,
    max_x: i64,
    max_y: i64,
    wrap: bool,
    tag_str: eistla_ir::StrId,
) -> Vec<Transition> {
    let x = match state.0[0] {
        Value::Int(v) => v,
        _ => 0,
    };
    let y = match state.0[1] {
        Value::Int(v) => v,
        _ => 0,
    };
    let mut out = Vec::new();
    if x < max_x || wrap {
        let nx = if x < max_x { x + 1 } else { 0 };
        let rec = Value::make_record(vec![(tag_str, Value::Int(nx + y))]);
        let set = Value::make_int_range(0, (nx + y) % 3 + 1);
        out.push(Transition {
            action_name: Some("StepX".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(nx), Value::Int(y), rec, set])),
        });
    }
    if y < max_y || wrap {
        let ny = if y < max_y { y + 1 } else { 0 };
        let rec = Value::make_record(vec![(tag_str, Value::Int(x + ny))]);
        let set = Value::make_int_range(0, (x + ny) % 3 + 1);
        out.push(Transition {
            action_name: Some("StepY".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(x), Value::Int(ny), rec, set])),
        });
    }
    out
}

fn next_counter(
    state: &State,
    max_n: i64,
    wrap: bool,
    shortcut_to: Option<(i64, i64)>,
    assert_at: Option<i64>,
) -> EvalResult<Vec<Transition>> {
    let x = MockEvaluator::state_x(&state.0);
    if let Some(target) = assert_at
        && x >= target
    {
        return Err(EvalError::new(
            EvalErrorKind::AssertFailed {
                message: format!("counter reached {x}"),
            },
            Span::default(),
        ));
    }
    let mut out = Vec::new();
    if x < max_n {
        out.push(Transition {
            action_name: Some("Incr".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(x + 1)])),
        });
    } else if wrap {
        out.push(Transition {
            action_name: Some("Wrap".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(0)])),
        });
    }
    if let Some((from, to)) = shortcut_to
        && x == from
    {
        out.push(Transition {
            action_name: Some("Jump".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(to)])),
        });
    }
    Ok(out)
}

fn next_symmetry(state: &State, atoms: &[eistla_ir::AtomId]) -> Vec<Transition> {
    let Value::Atom(cur_atom) = state.0[0] else {
        return Vec::new();
    };
    let Value::Int(step) = state.0[1] else {
        return Vec::new();
    };
    if step >= 4 {
        return Vec::new();
    }
    let mut out = vec![Transition {
        action_name: Some("Tick".to_owned()),
        span: None,
        state: State(Box::new([Value::Atom(cur_atom), Value::Int(step + 1)])),
    }];
    if step == 1 {
        for &next_atom in atoms {
            if next_atom != cur_atom {
                out.push(Transition {
                    action_name: Some("Handoff".to_owned()),
                    span: None,
                    state: State(Box::new([Value::Atom(next_atom), Value::Int(step + 1)])),
                });
            }
        }
    }
    out
}

const DYNAMIC_TEST_STATIC_TAGS: &[&str] = &[
    "static_tag",
    "static_tag_1",
    "static_tag_2",
    "static_tag_3",
    "static_tag_4",
    "static_tag_5",
    "static_tag_6",
    "static_tag_7",
];

fn pick_node1_static_tag(intern: &InternTable) -> eistla_ir::StrId {
    for &name in DYNAMIC_TEST_STATIC_TAGS {
        let id = intern.intern_str(name);
        let probe = State(Box::new([
            Value::Int(0),
            Value::Str(id),
            Value::AtomSet(0),
            Value::make_record(vec![]),
        ]));
        if probe.fingerprint128().expect("static probe fingerprint") % 2 == 1 {
            return id;
        }
    }
    panic!("no static tag hashed to node 1")
}

fn intern_dynamic_strings(
    intern: &InternTable,
    reverse_order: bool,
) -> (
    eistla_ir::StrId,
    eistla_ir::StrId,
    eistla_ir::StrId,
    eistla_ir::StrId,
) {
    if reverse_order {
        let k2 = intern.intern_str("dyn_k2");
        let k1 = intern.intern_str("dyn_k1");
        let beta = intern.intern_str("dyn_beta");
        let alpha = intern.intern_str("dyn_alpha");
        (alpha, beta, k1, k2)
    } else {
        let alpha = intern.intern_str("dyn_alpha");
        let beta = intern.intern_str("dyn_beta");
        let k1 = intern.intern_str("dyn_k1");
        let k2 = intern.intern_str("dyn_k2");
        (alpha, beta, k1, k2)
    }
}

fn next_dynamic_strings(
    state: &State,
    intern: &InternTable,
    max_n: i64,
    reverse_order: bool,
    join_barrier: Option<&(Arc<AtomicBool>, Arc<Barrier>)>,
) -> EvalResult<Vec<Transition>> {
    let (s_alpha, s_beta, s_k1, s_k2) = intern_dynamic_strings(intern, reverse_order);
    if let Some((entered, barrier)) = join_barrier
        && !entered.swap(true, Ordering::SeqCst)
    {
        barrier.wait();
    }
    let x = MockEvaluator::state_x(&state.0);
    let mut out = Vec::new();
    let set = Value::make_set(
        vec![Value::Str(s_alpha), Value::Str(s_beta)],
        Span::default(),
    )?;
    if x < 0 {
        let rec = Value::make_record(vec![(s_k1, Value::Str(s_alpha)), (s_k2, Value::Int(0))]);
        out.push(Transition {
            action_name: Some("JoinDyn".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(0), Value::Str(s_alpha), set, rec])),
        });
    } else if x < max_n {
        let next_x = x + 1;
        let next_s = if next_x % 2 == 0 { s_alpha } else { s_beta };
        let rec = Value::make_record(vec![(s_k1, Value::Str(next_s)), (s_k2, Value::Int(next_x))]);
        out.push(Transition {
            action_name: Some("StepDyn".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(next_x), Value::Str(next_s), set, rec])),
        });
    } else if max_n > 0 {
        let static_tag = pick_node1_static_tag(intern);
        out.push(Transition {
            action_name: Some("WrapDyn".to_owned()),
            span: None,
            state: State(Box::new([
                Value::Int(0),
                Value::Str(static_tag),
                Value::AtomSet(0),
                Value::make_record(vec![]),
            ])),
        });
    }
    Ok(out)
}

fn next_infinite(state: &State, trigger_at: i64) -> Vec<Transition> {
    let x = MockEvaluator::state_x(&state.0);
    match x.cmp(&trigger_at) {
        std::cmp::Ordering::Less => vec![Transition {
            action_name: Some("StepOk".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(x + 1)])),
        }],
        std::cmp::Ordering::Equal => vec![Transition {
            action_name: Some("GoInfinite".to_owned()),
            span: None,
            state: State(Box::new([Value::LazySet(Arc::new(LazySet::Builtin(
                BuiltinSet::Nat,
            )))])),
        }],
        std::cmp::Ordering::Greater => Vec::new(),
    }
}

fn make_deep_seq(depth: usize) -> Value {
    let mut v = Value::Int(0);
    for _ in 0..depth {
        v = Value::Seq(Arc::from([v]));
    }
    v
}

fn next_deep_owned(state: &State, deep_tag: i64, fail_tag: i64) -> Vec<Transition> {
    let x = MockEvaluator::state_x(&state.0);
    if x == 0 {
        vec![Transition {
            action_name: Some("GoDeepLocal".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(deep_tag), make_deep_seq(260)])),
        }]
    } else if x == deep_tag {
        vec![Transition {
            action_name: Some("GoFailRemote".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(fail_tag), Value::Int(0)])),
        }]
    } else {
        Vec::new()
    }
}

fn next_deep_unencodable(state: &State, trigger_at: i64) -> Vec<Transition> {
    let x = MockEvaluator::state_x(&state.0);
    match x.cmp(&trigger_at) {
        std::cmp::Ordering::Less => vec![Transition {
            action_name: Some("StepOk".to_owned()),
            span: None,
            state: State(Box::new([Value::Int(x + 1), Value::Seq(Arc::from([]))])),
        }],
        std::cmp::Ordering::Equal => {
            let mut v = Value::Int(0);
            for _ in 0..260 {
                v = Value::Seq(Arc::from([v]));
            }
            vec![Transition {
                action_name: Some("GoDeep".to_owned()),
                span: None,
                state: State(Box::new([Value::Int(0), v])),
            }]
        }
        std::cmp::Ordering::Greater => Vec::new(),
    }
}

fn next_dynamic_lazy_set(
    state: &State,
    intern: &InternTable,
    reverse_order: bool,
) -> EvalResult<Vec<Transition>> {
    let (s_alpha, s_beta, s_k1, s_k2) = intern_dynamic_strings(intern, reverse_order);
    let x = MockEvaluator::state_x(&state.0);
    let next_x = if x < 5 { x + 1 } else { 0 };
    let empty_rec_set = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
        (s_k1, Value::AtomSet(0)),
        (
            s_k2,
            Value::make_set(vec![Value::Str(s_alpha)], Span::default())?,
        ),
    ]))));
    let inner_set = if next_x % 2 == 0 {
        Value::make_set(
            vec![Value::Str(s_alpha), Value::Str(s_beta)],
            Span::default(),
        )?
    } else {
        Value::make_set(vec![Value::Str(s_beta)], Span::default())?
    };
    let nested_set = Value::Set(Arc::from([Value::LazySet(Arc::new(LazySet::Subset(
        inner_set,
    )))]));
    Ok(vec![Transition {
        action_name: Some("StepLazy".to_owned()),
        span: None,
        state: State(Box::new([Value::Int(next_x), empty_rec_set, nested_set])),
    }])
}

fn base_run_cfg(nodes: Vec<String>, node_id: usize, batch_size: usize) -> RunConfig {
    RunConfig {
        mode: RunMode::Check,
        workers: 2,
        seed: 1,
        fp_index: 0,
        check_deadlock: true,
        tool_mode: false,
        lncheck: String::new(),
        cluster: Some(ClusterConfig {
            nodes,
            node_id,
            batch_size,
        }),
        work_dir: PathBuf::from("."),
        config_path: PathBuf::from("mock.cfg"),
        root_module: "MockSpec".to_owned(),
        ..RunConfig::default()
    }
}

fn bind_ephemeral_listeners(n: usize) -> (Vec<TcpListener>, Vec<String>) {
    let mut listeners = Vec::with_capacity(n);
    let mut addrs = Vec::with_capacity(n);
    for _ in 0..n {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback");
        let addr = l.local_addr().expect("local_addr").to_string();
        listeners.push(l);
        addrs.push(addr);
    }
    (listeners, addrs)
}

fn run_n_node_cluster<F>(
    n: usize,
    batch_size: usize,
    check_deadlock: bool,
    opts: ClusterRunOptions,
    stagger_ms: &[u64],
    make_node: F,
) -> Vec<CheckOutcome>
where
    F: Fn(usize) -> (MockEvaluator, MockEvalContext) + Send + Sync,
{
    let (listeners, addrs) = bind_ephemeral_listeners(n);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n);
        for (node_id, listener) in listeners.into_iter().enumerate() {
            let mut cfg = base_run_cfg(addrs.clone(), node_id, batch_size);
            cfg.check_deadlock = check_deadlock;
            let delay = stagger_ms.get(node_id).copied().unwrap_or(0);
            let make_ref = &make_node;
            handles.push(scope.spawn(move || {
                if delay > 0 {
                    std::thread::sleep(Duration::from_millis(delay));
                }
                let (eval, ctx) = make_ref(node_id);
                run_cluster_with_listener(&eval, &ctx, &cfg, listener, opts)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("cluster node thread panicked"))
            .collect()
    })
}

fn verify_valid_trace(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    trace: &[eistla_ir::TraceState],
) {
    assert!(!trace.is_empty(), "counterexample trace must not be empty");
    let init_op = eval.spec().default_init.expect("default_init");
    let next_op = eval.spec().default_next.expect("default_next");
    let init_states = eval.generate_init(ctx, init_op).unwrap();
    assert!(
        init_states.contains(&trace[0].state),
        "trace must start at a valid Init state: got {:?}",
        trace[0]
    );
    for pair in trace.windows(2) {
        let successors = eval.generate_next(ctx, next_op, &pair[0].state).unwrap();
        assert!(
            successors.iter().any(|t| t.state == pair[1].state),
            "invalid transition in reconstructed trace: {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn distinct_states_match_across_1_3_4_nodes_on_grid_graph() {
    let make_base = || {
        let intern = Arc::new(InternTable::new());
        let tag_str = intern.intern_str("sum");
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            invariants: vec!["TypeOK".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Grid {
                max_x: 5,
                max_y: 4,
                wrap: true,
                tag_str,
            },
            4,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let res_1 = run_n_node_cluster(1, 2, true, ClusterRunOptions::default(), &[], |_| {
        make_base()
    });
    let counts_3: Vec<Arc<AtomicUsize>> = (0..3).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let res_3 = run_n_node_cluster(3, 2, true, ClusterRunOptions::default(), &[], |node_id| {
        let (eval, ctx) = make_base();
        (
            eval.with_expand_counter(Arc::clone(&counts_3[node_id])),
            ctx,
        )
    });
    let counts_4: Vec<Arc<AtomicUsize>> = (0..4).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let res_4 = run_n_node_cluster(4, 3, true, ClusterRunOptions::default(), &[], |node_id| {
        let (eval, ctx) = make_base();
        (
            eval.with_expand_counter(Arc::clone(&counts_4[node_id])),
            ctx,
        )
    });

    let CheckOutcome::Success(s1) = &res_1[0] else {
        panic!("1-node expected Success, got {:?}", res_1[0]);
    };
    assert_eq!(s1.distinct_states, 30);
    assert_eq!(s1.states_generated, 61);
    assert_eq!(s1.queue_left, 0);

    for (idx, out) in res_3.iter().enumerate() {
        let CheckOutcome::Success(s3) = out else {
            panic!("3-node[{idx}] expected Success, got {out:?}");
        };
        assert_eq!(s3.distinct_states, s1.distinct_states);
        assert_eq!(s3.states_generated, s1.states_generated);
    }
    let exp_3: Vec<usize> = counts_3.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    assert!(
        exp_3.iter().all(|&n| n > 0),
        "3-node run must expand states across all partitions, got {exp_3:?}"
    );
    assert_eq!(
        u64::try_from(exp_3.iter().sum::<usize>()).unwrap(),
        s1.distinct_states
    );

    for (idx, out) in res_4.iter().enumerate() {
        let CheckOutcome::Success(s4) = out else {
            panic!("4-node[{idx}] expected Success, got {out:?}");
        };
        assert_eq!(s4.distinct_states, s1.distinct_states);
        assert_eq!(s4.states_generated, s1.states_generated);
    }
    let exp_4: Vec<usize> = counts_4.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    assert!(
        exp_4.iter().all(|&n| n > 0),
        "4-node run must expand states across all partitions, got {exp_4:?}"
    );
    assert_eq!(
        u64::try_from(exp_4.iter().sum::<usize>()).unwrap(),
        s1.distinct_states
    );
}

fn make_sym_fixture(
    limit: Option<i64>,
    subgroup_only: bool,
) -> impl Fn(usize) -> (MockEvaluator, MockEvalContext) + Send + Sync {
    move |_| {
        let intern = Arc::new(InternTable::new());
        let a0 = intern.intern_atom("a0");
        let a1 = intern.intern_atom("a1");
        let a2 = intern.intern_atom("a2");
        let atoms = vec![a0, a1, a2];
        let perms = if subgroup_only {
            vec![
                Perm::from_mapping(vec![a0, a1, a2]),
                Perm::from_mapping(vec![a1, a0, a2]),
            ]
        } else {
            vec![
                Perm::from_mapping(vec![a0, a1, a2]),
                Perm::from_mapping(vec![a1, a0, a2]),
                Perm::from_mapping(vec![a0, a2, a1]),
                Perm::from_mapping(vec![a2, a1, a0]),
                Perm::from_mapping(vec![a1, a2, a0]),
                Perm::from_mapping(vec![a2, a0, a1]),
            ]
        };
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            invariants: vec!["BelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Symmetry {
                atoms: atoms.clone(),
                bad_pair: None,
            },
            2,
        );
        eval.inv_limit = limit;
        eval.setup_standard_ops();
        let ctx = MockEvalContext::new(intern, cfg).with_perms(perms);
        (eval, ctx)
    }
}

#[test]
fn symmetry_canonical_counts_match_across_1_3_4_nodes() {
    // 5 steps (0..=4), all 3 atoms symmetric -> exactly 5 canonical states!
    let r1 = run_n_node_cluster(
        1,
        2,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(None, false),
    );
    let r3 = run_n_node_cluster(
        3,
        2,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(None, false),
    );
    let r4 = run_n_node_cluster(
        4,
        1,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(None, false),
    );
    for res in [&r1, &r3, &r4] {
        for out in res {
            let CheckOutcome::Success(stats) = out else {
                panic!("expected Success under symmetry, got {out:?}");
            };
            assert_eq!(stats.distinct_states, 5);
        }
    }

    // Subgroup symmetry {id, swap(a0, a1)} leaving a2 distinct -> 2 * 5 = 10 states.
    let s1 = run_n_node_cluster(
        1,
        2,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(None, true),
    );
    let s3 = run_n_node_cluster(
        3,
        2,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(None, true),
    );
    for res in [&s1, &s3] {
        for out in res {
            let CheckOutcome::Success(stats) = out else {
                panic!("expected Success under subgroup symmetry, got {out:?}");
            };
            assert_eq!(stats.distinct_states, 10);
        }
    }
}

#[test]
fn symmetry_invariant_violation_yields_valid_unpermuted_trace() {
    let viol = run_n_node_cluster(
        3,
        1,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(Some(3), false),
    );
    let (eval, ctx) = make_sym_fixture(Some(3), false)(0);
    let CheckOutcome::Violated(
        Violation::Invariant {
            name,
            in_init,
            trace,
        },
        _,
    ) = &viol[0]
    else {
        panic!("expected invariant violation on node 0, got {:?}", viol[0]);
    };
    assert_eq!(name, "BelowLimit");
    assert!(!in_init);
    assert_eq!(trace.len(), 4);
    verify_valid_trace(&eval, &ctx, trace);
    assert!(!matches!(
        eval.eval_op(
            &ctx,
            eval.spec().find_op("BelowLimit").unwrap().id,
            &trace.last().unwrap().state.0,
            None,
            false,
            &[]
        )
        .unwrap(),
        Value::Bool(true)
    ));
}

#[test]
fn cross_node_shortest_trace_reconstruction_and_invariant_violation() {
    // 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7, plus shortcut 1 -> 5 (so shortest path to 7 is 0->1->5->6->7: length 5!).
    let make = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            invariants: vec!["BelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 8,
                wrap: false,
                shortcut_to: Some((1, 5)),
                assert_at: None,
            },
            1,
        );
        eval.inv_limit = Some(7);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let res = run_n_node_cluster(4, 1, true, ClusterRunOptions::default(), &[], make);
    let (eval, ctx) = make(0);
    let CheckOutcome::Violated(
        Violation::Invariant {
            name,
            in_init,
            trace,
        },
        _,
    ) = &res[0]
    else {
        panic!("expected Invariant violation, got {:?}", res[0]);
    };
    assert_eq!(name, "BelowLimit");
    assert!(!in_init);
    assert_eq!(
        trace.len(),
        5,
        "expected shortest path 0->1->5->6->7, got {trace:?}"
    );
    verify_valid_trace(&eval, &ctx, trace);
    assert_eq!(trace.last().unwrap().state.0[0], Value::Int(7));
}

#[test]
fn box_invariant_and_action_property_violations_across_nodes() {
    // Box invariant []BelowLimit via PROPERTY
    let make_box = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            properties: vec!["AlwaysBelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 5,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.inv_limit = Some(3);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let box_res = run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], make_box);
    let (box_eval, box_ctx) = make_box(0);
    let CheckOutcome::Violated(
        Violation::Invariant {
            name,
            in_init,
            trace,
        },
        _,
    ) = &box_res[0]
    else {
        panic!("expected box invariant violation, got {:?}", box_res[0]);
    };
    assert_eq!(name, "AlwaysBelowLimit");
    assert!(!in_init);
    assert_eq!(trace.len(), 4);
    verify_valid_trace(&box_eval, &box_ctx, trace);

    // Action property [][MonotoneStep]_x via PROPERTY (violated on wrap 4 -> 0)
    let make_act = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            properties: vec!["Monotone".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 4,
                wrap: true,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let act_res = run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], make_act);
    let (act_eval, act_ctx) = make_act(0);
    let CheckOutcome::Violated(
        Violation::ActionProperty {
            label,
            in_init,
            trace,
            ..
        },
        _,
    ) = &act_res[0]
    else {
        panic!("expected ActionProperty violation, got {:?}", act_res[0]);
    };
    assert_eq!(label, "Monotone");
    assert!(!in_init);
    assert_eq!(trace.len(), 6);
    verify_valid_trace(&act_eval, &act_ctx, trace);
    let checks = classify_cfg_checks(act_eval.spec(), act_ctx.cfg(), &|id| id).unwrap();
    let prop_ok = eval_box_action_check(
        &act_eval,
        &act_ctx,
        &checks.action_props[0],
        &trace[trace.len() - 2].state,
        &trace[trace.len() - 1].state,
    )
    .unwrap();
    assert!(!prop_ok, "final transition must violate Monotone");
}

#[test]
fn deadlock_detection_and_ignore_flag() {
    let make_deadlock = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 4,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let dl = run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], make_deadlock);
    let (dl_eval, dl_ctx) = make_deadlock(0);
    let CheckOutcome::Violated(Violation::Deadlock { trace }, _) = &dl[0] else {
        panic!("expected Deadlock, got {:?}", dl[0]);
    };
    assert_eq!(trace.len(), 5);
    verify_valid_trace(&dl_eval, &dl_ctx, trace);

    let no_dl = run_n_node_cluster(
        3,
        1,
        false,
        ClusterRunOptions::default(),
        &[],
        make_deadlock,
    );
    assert!(matches!(
        no_dl[0],
        CheckOutcome::Success(ref s) if s.distinct_states == 5
    ));
}

#[test]
fn init_property_invariant_and_assume_violations() {
    let make_init_prop = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            properties: vec!["StartsPositive".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 3,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let init_res = run_n_node_cluster(
        3,
        1,
        true,
        ClusterRunOptions::default(),
        &[],
        make_init_prop,
    );
    assert!(matches!(
        init_res[0],
        CheckOutcome::Violated(
            Violation::ActionProperty {
                in_init: true,
                ref label,
                ref trace,
                ..
            },
            _
        ) if label == "StartsPositive" && trace.len() == 1
    ));

    let make_init_inv = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            invariants: vec!["BelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 3,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.inv_limit = Some(0);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let init_inv_res =
        run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], make_init_inv);
    assert!(matches!(
        init_inv_res[0],
        CheckOutcome::Violated(
            Violation::Invariant {
                in_init: true,
                ref name,
                ref trace,
            },
            _
        ) if name == "BelowLimit" && trace.len() == 1
    ));
}

#[test]
fn assume_false_and_eval_error_violations() {
    let make_assume = |res: EvalResult<bool>| {
        move |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 2,
                    wrap: false,
                    shortcut_to: None,
                    assert_at: None,
                },
                1,
            );
            eval.setup_standard_ops();
            eval.spec.assumes.push(AssumeDef {
                name: Some("Positive".to_owned()),
                expr: HirExpr::Bool(false),
                span: Span::new(ModuleId(0), 7, 1, 7, 20),
            });
            eval.assumes.push(res.clone());
            (eval, MockEvalContext::new(intern, cfg))
        }
    };
    let assume_false = run_n_node_cluster(
        3,
        1,
        true,
        ClusterRunOptions::default(),
        &[],
        make_assume(Ok(false)),
    );
    assert!(matches!(
        assume_false[0],
        CheckOutcome::Violated(Violation::AssumptionFalse { .. }, _)
    ));
    let assume_err = run_n_node_cluster(
        3,
        1,
        true,
        ClusterRunOptions::default(),
        &[],
        make_assume(Err(EvalError::new(
            EvalErrorKind::DivisionByZero,
            Span::default(),
        ))),
    );
    assert!(matches!(
        assume_err[0],
        CheckOutcome::Violated(Violation::AssumptionEvalError { .. }, _)
    ));
}

#[test]
fn assert_failures_in_next_and_invariant() {
    let make_assert_next = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 5,
                wrap: false,
                shortcut_to: None,
                assert_at: Some(3),
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let assert_next = run_n_node_cluster(
        3,
        1,
        true,
        ClusterRunOptions::default(),
        &[],
        make_assert_next,
    );
    assert!(matches!(
        assert_next[0],
        CheckOutcome::Violated(
            Violation::AssertFailure {
                exit_code: 14,
                in_init: false,
                ..
            },
            _
        )
    ));

    let make_assert_inv = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            invariants: vec!["AssertInv".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 5,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.assert_in_inv_at = Some(3);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let assert_inv = run_n_node_cluster(
        3,
        1,
        true,
        ClusterRunOptions::default(),
        &[],
        make_assert_inv,
    );
    assert!(matches!(
        assert_inv[0],
        CheckOutcome::Violated(
            Violation::AssertFailure {
                exit_code: 76,
                in_init: false,
                ..
            },
            _
        )
    ));
}

#[test]
fn constraints_and_action_constraints_filter_states() {
    // CONSTRAINT BoundX (x <= 2) + ACTION_CONSTRAINT ForbidJump (|x'-x| <= 1)
    // prunes shortcut 1->5 and stops at x=2 -> 3 distinct states!
    let make_constrained = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            constraints: vec!["BoundX".to_owned()],
            action_constraints: vec!["ForbidJump".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 6,
                wrap: false,
                shortcut_to: Some((1, 2)),
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let constrained = run_n_node_cluster(
        3,
        1,
        false,
        ClusterRunOptions::default(),
        &[],
        make_constrained,
    );
    assert!(matches!(
        constrained[0],
        CheckOutcome::Success(ref s) if s.distinct_states == 3
    ));
}

#[test]
fn action_constraint_pruning_all_transitions_is_not_deadlock() {
    // Mutation guard for cluster/src/node.rs: deadlock checking MUST inspect
    // raw transitions from Next *before* ACTION_CONSTRAINT pruning (matching
    // TLC 1.7.4). From x=1, Jump->5 is generated by Next and pruned by
    // ForbidJump (|5-1| > 1), so no deadlock occurs and checking succeeds with 2 states.
    let make = |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            action_constraints: vec!["ForbidJump".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 1,
                wrap: false,
                shortcut_to: Some((1, 5)),
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };
    let outcomes = run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], make);
    for (node_id, outcome) in outcomes.iter().enumerate() {
        assert!(
            matches!(outcome, CheckOutcome::Success(stats) if stats.distinct_states == 2),
            "node {node_id} expected Success(distinct=2) when ACTION_CONSTRAINT prunes all transitions, got {outcome:?}"
        );
    }
}

#[test]
fn staggered_startup_and_delayed_batches_stress_quiescence() {
    let make = |_| {
        let intern = Arc::new(InternTable::new());
        let tag_str = intern.intern_str("sum");
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["TypeOK".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Grid {
                max_x: 5,
                max_y: 4,
                wrap: true,
                tag_str,
            },
            4,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    };

    let opts = ClusterRunOptions {
        batch_delay: Duration::from_millis(20),
        quiescence_poll_interval: Duration::from_millis(2),
        handshake_timeout: Duration::from_secs(10),
    };
    // Stagger node 1 (+120ms) and node 2 (+240ms) and delay every outgoing batch 20ms.
    let res = run_n_node_cluster(3, 2, true, opts, &[0, 120, 240], make);
    for (idx, out) in res.iter().enumerate() {
        let CheckOutcome::Success(stats) = out else {
            panic!("node {idx} expected Success under delayed batches, got {out:?}");
        };
        assert_eq!(stats.distinct_states, 30);
        assert_eq!(stats.states_generated, 61);
    }
}

#[test]
fn vocab_hash_mismatch_fails_handshake_fast() {
    let res = run_n_node_cluster(2, 4, true, ClusterRunOptions::default(), &[], |node_id| {
        let intern = Arc::new(InternTable::new());
        let tag_str = intern.intern_str("sum");
        if node_id == 1 {
            let _ = intern.intern_str("extra_unshared_symbol");
        }
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Grid {
                max_x: 1,
                max_y: 1,
                wrap: false,
                tag_str,
            },
            4,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    });

    assert!(
        matches!(res[0], CheckOutcome::ConfigError(ref msg) if msg.contains("vocab_hash")),
        "expected vocab_hash ConfigError on node 0, got {:?}",
        res[0]
    );
    assert!(
        matches!(res[1], CheckOutcome::ConfigError(ref msg) if msg.contains("vocab_hash")),
        "expected vocab_hash ConfigError on node 1, got {:?}",
        res[1]
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn run_cluster_direct_single_node_and_config_guards() {
    let intern = Arc::new(InternTable::new());
    let cfg = CfgFile {
        specification: Some("Spec".to_owned()),
        ..CfgFile::default()
    };
    let mut eval = MockEvaluator::new(
        MockKind::Counter {
            max_n: 5,
            wrap: true,
            shortcut_to: None,
            assert_at: None,
        },
        1,
    );
    eval.setup_standard_ops();
    let _liveness_op = eval.add_op(
        "EventuallyFive",
        OpLevel::Temporal,
        HirExpr::Eventually(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: Span::default(),
                }),
                rhs: Box::new(HirExpr::Int(5)),
                span: Span::default(),
            }),
            Span::default(),
        ),
    );
    let ctx = MockEvalContext::new(Arc::clone(&intern), cfg);

    // Direct run_cluster on 1-node 127.0.0.1:0 succeeds.
    let run_cfg = base_run_cfg(vec!["127.0.0.1:0".to_owned()], 0, 4);
    assert!(matches!(
        run_cluster(&eval, &ctx, &run_cfg),
        CheckOutcome::Success(ref s) if s.distinct_states == 6
    ));

    // Simulate mode now succeeds on cluster.
    let mut sim_cfg = run_cfg.clone();
    sim_cfg.mode = RunMode::Simulate {
        traces: 2,
        depth: 10,
    };
    assert!(matches!(
        run_cluster(&eval, &ctx, &sim_cfg),
        CheckOutcome::Success(ref s) if s.states_checked >= 2
    ));

    // Guard: out-of-range node_id rejected.
    let bad_node_cfg = base_run_cfg(vec!["127.0.0.1:0".to_owned()], 1, 4);
    assert!(matches!(
        run_cluster(&eval, &ctx, &bad_node_cfg),
        CheckOutcome::ConfigError(_)
    ));

    // Positive support: -dfid (multi-worker rejected cleanly, single-worker succeeds),
    // -checkpoint (writes vars.chkpt on clean completion), and -recover (restores state).
    let mut dfid_multi_cfg = run_cfg.clone();
    dfid_multi_cfg.dfid_max = Some(6);
    assert!(matches!(
        run_cluster(&eval, &ctx, &dfid_multi_cfg),
        CheckOutcome::Violated(Violation::EvalFailure { exit_code: 255, ref message, .. }, _)
            if message.contains("-workers 1")
    ));
    let mut dfid_cfg = run_cfg.clone();
    dfid_cfg.workers = 1;
    dfid_cfg.dfid_max = Some(6);
    let dfid_out = run_cluster(&eval, &ctx, &dfid_cfg);
    assert!(
        matches!(dfid_out, CheckOutcome::Success(ref s) if s.distinct_states == 6),
        "unexpected dfid_out: {dfid_out:?}"
    );
    let chkpt_dir = std::env::temp_dir().join(format!(
        "eistla_cluster_loopback_chkpt_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&chkpt_dir);
    let mut chkpt_cfg = run_cfg.clone();
    chkpt_cfg.checkpoint_mins = Some(0);
    chkpt_cfg.metadir = Some(chkpt_dir.clone());
    let chkpt_out = run_cluster(&eval, &ctx, &chkpt_cfg);
    assert!(
        matches!(chkpt_out, CheckOutcome::Success(ref s) if s.distinct_states == 6),
        "unexpected chkpt_out: {chkpt_out:?}"
    );
    let actual_chkpt_dir = chkpt_dir.join(format!("chkpt_{}", std::process::id()));
    assert!(
        actual_chkpt_dir.join("vars.chkpt").is_file(),
        "expected vars.chkpt in {}",
        actual_chkpt_dir.display()
    );
    let mut rec_cfg = run_cfg.clone();
    rec_cfg.recover_dir = Some(actual_chkpt_dir);
    let rec_out = run_cluster(&eval, &ctx, &rec_cfg);
    assert!(
        matches!(rec_out, CheckOutcome::Success(ref s) if s.distinct_states == 6),
        "unexpected rec_out: {rec_out:?}"
    );
    let _ = std::fs::remove_dir_all(&chkpt_dir);

    // Temporal liveness property now succeeds on cluster.
    let live_ctx = MockEvalContext::new(
        Arc::clone(&intern),
        CfgFile {
            specification: Some("Spec".to_owned()),
            properties: vec!["EventuallyFive".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(matches!(
        run_cluster(&eval, &live_ctx, &run_cfg),
        CheckOutcome::Success(ref s) if s.distinct_states == 6
    ));

    // Guard: SPECIFICATION + INIT conflict rejected.
    let conflict_ctx = MockEvalContext::new(
        intern,
        CfgFile {
            specification: Some("Spec".to_owned()),
            init: Some("Init".to_owned()),
            ..CfgFile::default()
        },
    );
    assert!(matches!(
        run_cluster(&eval, &conflict_ctx, &run_cfg),
        CheckOutcome::ConfigError(_)
    ));
}

struct MockPeerAbortServer {
    node_id: u32,
    num_nodes: u32,
    fatal_error: String,
}

#[tonic::async_trait]
impl eistla_cluster::proto::cluster_service_server::ClusterService for MockPeerAbortServer {
    async fn handshake(
        &self,
        request: tonic::Request<eistla_cluster::proto::HandshakeRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::HandshakeResponse>, tonic::Status> {
        let req = request.into_inner();
        Ok(tonic::Response::new(
            eistla_cluster::proto::HandshakeResponse {
                ok: true,
                node_id: self.node_id,
                num_nodes: self.num_nodes,
                vocab_hash: req.vocab_hash,
                error: String::new(),
            },
        ))
    }

    async fn stream_states(
        &self,
        request: tonic::Request<tonic::Streaming<eistla_cluster::proto::StateBatch>>,
    ) -> Result<tonic::Response<eistla_cluster::proto::StreamAck>, tonic::Status> {
        let mut stream = request.into_inner();
        let mut batches_acked = 0u64;
        let mut states_acked = 0u64;
        while let Ok(Some(batch)) = stream.message().await {
            batches_acked += 1;
            states_acked += u64::try_from(batch.items.len()).unwrap_or(0);
        }
        Ok(tonic::Response::new(eistla_cluster::proto::StreamAck {
            batches_acked,
            states_acked,
        }))
    }

    async fn query_quiescence(
        &self,
        _request: tonic::Request<eistla_cluster::proto::QuiescenceProbe>,
    ) -> Result<tonic::Response<eistla_cluster::proto::QuiescenceStatus>, tonic::Status> {
        Ok(tonic::Response::new(
            eistla_cluster::proto::QuiescenceStatus {
                node_id: self.node_id,
                sent_count: 0,
                recv_count: 0,
                active_workers: 0,
                distinct_count: 0,
                generated_count: 0,
                max_depth: 0,
                aborted: true,
                checked_count: 0,
                fatal_error: self.fatal_error.clone(),
                queue_left: 0,
                graceful_exit: false,
                ..Default::default()
            },
        ))
    }

    async fn report_violation(
        &self,
        _request: tonic::Request<eistla_cluster::proto::ViolationNotice>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn fetch_parent(
        &self,
        _request: tonic::Request<eistla_cluster::proto::ParentRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::ParentResponse>, tonic::Status> {
        Ok(tonic::Response::new(
            eistla_cluster::proto::ParentResponse {
                found: false,
                ..eistla_cluster::proto::ParentResponse::default()
            },
        ))
    }

    async fn sync_registers(
        &self,
        _request: tonic::Request<eistla_cluster::proto::SyncRegistersRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn request_exit(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn collect_node_end_data(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<eistla_cluster::proto::NodeEndData>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::NodeEndData {
            node_id: self.node_id,
            ..eistla_cluster::proto::NodeEndData::default()
        }))
    }

    type StreamLivenessShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::LivenessShardChunk, tonic::Status>,
    >;

    async fn stream_liveness_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::LivenessShardRequest>,
    ) -> Result<tonic::Response<Self::StreamLivenessShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }

    type StreamDumpShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::DumpShardChunk, tonic::Status>,
    >;

    async fn stream_dump_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<Self::StreamDumpShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }

    type StreamCheckpointShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::CheckpointShardChunk, tonic::Status>,
    >;

    async fn stream_checkpoint_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<Self::StreamCheckpointShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }

    async fn report_sim_summary(
        &self,
        _request: tonic::Request<eistla_cluster::proto::SimSummary>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }
}

struct MockCrashCoordinatorServer {
    stream_opened_tx: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

#[tonic::async_trait]
impl eistla_cluster::proto::cluster_service_server::ClusterService for MockCrashCoordinatorServer {
    async fn handshake(
        &self,
        request: tonic::Request<eistla_cluster::proto::HandshakeRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::HandshakeResponse>, tonic::Status> {
        let req = request.into_inner();
        Ok(tonic::Response::new(
            eistla_cluster::proto::HandshakeResponse {
                ok: true,
                node_id: 0,
                num_nodes: 2,
                vocab_hash: req.vocab_hash,
                error: String::new(),
            },
        ))
    }

    async fn stream_states(
        &self,
        request: tonic::Request<tonic::Streaming<eistla_cluster::proto::StateBatch>>,
    ) -> Result<tonic::Response<eistla_cluster::proto::StreamAck>, tonic::Status> {
        if let Some(tx) = self.stream_opened_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let mut stream = request.into_inner();
        while let Ok(Some(_)) = stream.message().await {}
        Ok(tonic::Response::new(
            eistla_cluster::proto::StreamAck::default(),
        ))
    }

    async fn query_quiescence(
        &self,
        _request: tonic::Request<eistla_cluster::proto::QuiescenceProbe>,
    ) -> Result<tonic::Response<eistla_cluster::proto::QuiescenceStatus>, tonic::Status> {
        Ok(tonic::Response::new(
            eistla_cluster::proto::QuiescenceStatus::default(),
        ))
    }

    async fn report_violation(
        &self,
        _request: tonic::Request<eistla_cluster::proto::ViolationNotice>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn fetch_parent(
        &self,
        _request: tonic::Request<eistla_cluster::proto::ParentRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::ParentResponse>, tonic::Status> {
        Ok(tonic::Response::new(
            eistla_cluster::proto::ParentResponse::default(),
        ))
    }

    async fn sync_registers(
        &self,
        _request: tonic::Request<eistla_cluster::proto::SyncRegistersRequest>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn request_exit(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    async fn collect_node_end_data(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<eistla_cluster::proto::NodeEndData>, tonic::Status> {
        Ok(tonic::Response::new(
            eistla_cluster::proto::NodeEndData::default(),
        ))
    }

    type StreamLivenessShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::LivenessShardChunk, tonic::Status>,
    >;

    async fn stream_liveness_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::LivenessShardRequest>,
    ) -> Result<tonic::Response<Self::StreamLivenessShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }

    type StreamDumpShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::DumpShardChunk, tonic::Status>,
    >;

    async fn stream_dump_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<Self::StreamDumpShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }

    async fn report_sim_summary(
        &self,
        _request: tonic::Request<eistla_cluster::proto::SimSummary>,
    ) -> Result<tonic::Response<eistla_cluster::proto::Empty>, tonic::Status> {
        Ok(tonic::Response::new(eistla_cluster::proto::Empty {}))
    }

    type StreamCheckpointShardStream = tokio_stream::wrappers::ReceiverStream<
        Result<eistla_cluster::proto::CheckpointShardChunk, tonic::Status>,
    >;

    async fn stream_checkpoint_shard(
        &self,
        _request: tonic::Request<eistla_cluster::proto::Empty>,
    ) -> Result<tonic::Response<Self::StreamCheckpointShardStream>, tonic::Status> {
        let (_tx, rx) = tokio::sync::mpsc::channel(1);
        Ok(tonic::Response::new(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
    }
}

#[test]
fn peer_abort_without_violation_or_with_fatal_error_returns_config_error() {
    for fatal_error in ["simulated peer crash".to_owned(), String::new()] {
        let (listeners, addrs) = bind_ephemeral_listeners(2);
        let mut it = listeners.into_iter();
        let coord_listener = it.next().unwrap();
        let mock_listener = it.next().unwrap();
        mock_listener.set_nonblocking(true).unwrap();

        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let fatal_clone = fatal_error.clone();
        let peer_handle = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                let tokio_listener = tokio::net::TcpListener::from_std(mock_listener).unwrap();
                let svc = eistla_cluster::proto::cluster_service_server::ClusterServiceServer::new(
                    MockPeerAbortServer {
                        node_id: 1,
                        num_nodes: 2,
                        fatal_error: fatal_clone,
                    },
                );
                let _ = tonic::transport::Server::builder()
                    .add_service(svc)
                    .serve_with_incoming_shutdown(
                        tokio_stream::wrappers::TcpListenerStream::new(tokio_listener),
                        async move {
                            let _ = stop_rx.await;
                        },
                    )
                    .await;
            });
        });

        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 3,
                wrap: true,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        let ctx = MockEvalContext::new(intern, cfg);
        let mut run_cfg = base_run_cfg(addrs, 0, 1);
        run_cfg.check_deadlock = false;

        let started = std::time::Instant::now();
        let outcome = run_cluster_with_listener(
            &eval,
            &ctx,
            &run_cfg,
            coord_listener,
            ClusterRunOptions {
                handshake_timeout: Duration::from_secs(3),
                ..ClusterRunOptions::default()
            },
        );
        let elapsed = started.elapsed();
        let _ = stop_tx.send(());
        let _ = peer_handle.join();

        assert!(
            elapsed < Duration::from_secs(3),
            "quiescence abort handling must finish in bounded time, took {elapsed:?}"
        );
        match outcome {
            CheckOutcome::ConfigError(msg) => {
                if !fatal_error.is_empty() {
                    assert!(
                        msg.contains(&fatal_error),
                        "expected fatal error message to propagate, got: {msg}"
                    );
                }
            }
            other => {
                panic!("expected ConfigError when peer aborts without violation, got {other:?}")
            }
        }
    }
}

#[test]
fn coordinator_crash_aborts_peer_with_config_error_in_bounded_time() {
    let (listeners, addrs) = bind_ephemeral_listeners(2);
    let mut it = listeners.into_iter();
    let coord_listener = it.next().unwrap();
    let peer_listener = it.next().unwrap();
    coord_listener.set_nonblocking(true).unwrap();

    let (opened_tx, opened_rx) = tokio::sync::oneshot::channel::<()>();
    let coord_handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let tokio_listener = tokio::net::TcpListener::from_std(coord_listener).unwrap();
            let svc = eistla_cluster::proto::cluster_service_server::ClusterServiceServer::new(
                MockCrashCoordinatorServer {
                    stream_opened_tx: std::sync::Mutex::new(Some(opened_tx)),
                },
            );
            let server_fut = tonic::transport::Server::builder()
                .add_service(svc)
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(
                    tokio_listener,
                ));
            tokio::select! {
                _ = server_fut => {}
                () = async move {
                    let _ = opened_rx.await;
                    tokio::time::sleep(Duration::from_millis(50)).await;
                } => {}
            }
        });
    });

    let intern = Arc::new(InternTable::new());
    let cfg = CfgFile {
        specification: Some("Spec".to_owned()),
        ..CfgFile::default()
    };
    let mut eval = MockEvaluator::new(
        MockKind::Counter {
            max_n: 2,
            wrap: true,
            shortcut_to: None,
            assert_at: None,
        },
        1,
    );
    eval.setup_standard_ops();
    let ctx = MockEvalContext::new(intern, cfg);
    let mut run_cfg = base_run_cfg(addrs, 1, 1);
    run_cfg.check_deadlock = false;

    let started = std::time::Instant::now();
    let outcome = run_cluster_with_listener(
        &eval,
        &ctx,
        &run_cfg,
        peer_listener,
        ClusterRunOptions {
            handshake_timeout: Duration::from_secs(3),
            ..ClusterRunOptions::default()
        },
    );
    let elapsed = started.elapsed();
    let _ = coord_handle.join();

    assert!(
        elapsed < Duration::from_secs(5),
        "peer must detect crashed coordinator within 5s, took {elapsed:?}"
    );
    assert!(
        matches!(outcome, CheckOutcome::ConfigError(_)),
        "expected ConfigError when coordinator crashes, got {outcome:?}"
    );
}

fn make_dynamic_node(
    intern: Arc<InternTable>,
    reverse_intern_order: bool,
    violate_at: Option<i64>,
) -> (MockEvaluator, MockEvalContext) {
    let mut invariants = Vec::new();
    if violate_at.is_some() {
        invariants.push("BelowLimit".to_owned());
    }
    let cfg = CfgFile {
        specification: Some("Spec".to_owned()),
        invariants,
        ..CfgFile::default()
    };
    let mut eval = MockEvaluator::new(
        MockKind::DynamicStrings {
            intern: Arc::clone(&intern),
            max_n: 9,
            reverse_intern_order,
            violate_at,
            join_barrier: None,
        },
        4,
    );
    eval.setup_standard_ops();
    let ctx = MockEvalContext::new(intern, cfg);
    (eval, ctx)
}

#[test]
fn two_node_dynamic_strings_opposite_intern_order_parity_and_violation() {
    // 1. Clean 1-node vs 2-node run with opposite dynamic intern orders & batch_size=1.
    let single = run_n_node_cluster(1, 1, true, ClusterRunOptions::default(), &[0], |_| {
        make_dynamic_node(
            Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
            false,
            None,
        )
    });
    let part1_interns = [
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
    ];
    let two_node = run_n_node_cluster(
        2,
        1,
        true,
        ClusterRunOptions::default(),
        &[0, 0],
        |node_id| make_dynamic_node(Arc::clone(&part1_interns[node_id]), node_id == 1, None),
    );

    let single_distinct = match &single[0] {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected 1-node success, got {other:?}"),
    };
    assert_eq!(single_distinct, 10);
    for (idx, out) in two_node.iter().enumerate() {
        match out {
            CheckOutcome::Success(stats) => assert_eq!(
                stats.distinct_states, single_distinct,
                "node {idx} distinct_states mismatch"
            ),
            other => panic!("expected node {idx} success, got {other:?}"),
        }
    }
    assert_ne!(
        part1_interns[0].lookup_str("dyn_alpha"),
        part1_interns[1].lookup_str("dyn_alpha"),
        "nodes must assign distinct dynamic StrIds to dyn_alpha in part 1"
    );
    assert_ne!(
        part1_interns[0].lookup_str("dyn_k2"),
        part1_interns[1].lookup_str("dyn_k2"),
        "nodes must assign distinct dynamic StrIds to dyn_k2 in part 1"
    );

    // 2. Violation on a dynamic-string state returns shortest trace decoded locally on both nodes.
    let node_interns = [
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
    ];
    let violated_nodes = run_n_node_cluster(
        2,
        1,
        true,
        ClusterRunOptions::default(),
        &[0, 0],
        |node_id| make_dynamic_node(Arc::clone(&node_interns[node_id]), node_id == 1, Some(3)),
    );
    assert_ne!(
        node_interns[0].lookup_str("dyn_alpha"),
        node_interns[1].lookup_str("dyn_alpha"),
        "nodes must assign distinct dynamic StrIds to dyn_alpha in part 2"
    );
    for (idx, out) in violated_nodes.iter().enumerate() {
        let expect_beta = node_interns[idx]
            .lookup_str("dyn_beta")
            .expect("dyn_beta interned on node");
        let expect_k1 = node_interns[idx]
            .lookup_str("dyn_k1")
            .expect("dyn_k1 interned on node");
        let expect_k2 = node_interns[idx]
            .lookup_str("dyn_k2")
            .expect("dyn_k2 interned on node");
        match out {
            CheckOutcome::Violated(Violation::Invariant { name, trace, .. }, _) => {
                assert_eq!(name, "BelowLimit");
                assert_eq!(trace.len(), 4, "shortest trace from 0..=3 has length 4");
                let last = &trace[3].state;
                assert_eq!(last.0[0], Value::Int(3));
                assert_eq!(last.0[1], Value::Str(expect_beta));
                assert!(
                    last.0[2]
                        .contains(&Value::Str(expect_beta), Span::default())
                        .unwrap()
                );
                assert_eq!(
                    last.0[3]
                        .apply(&Value::Str(expect_k1), Span::default())
                        .unwrap(),
                    Value::Str(expect_beta)
                );
                assert_eq!(
                    last.0[3]
                        .apply(&Value::Str(expect_k2), Span::default())
                        .unwrap(),
                    Value::Int(3)
                );
            }
            other => panic!("expected Invariant violation on node {idx}, got {other:?}"),
        }
    }
}

#[test]
fn two_node_infinite_next_broadcasts_valid_prefix_eval_failure() {
    let outcomes = run_n_node_cluster(2, 1, true, ClusterRunOptions::default(), &[0, 0], |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(MockKind::InfiniteNext { trigger_at: 2 }, 1);
        eval.setup_standard_ops();
        let ctx = MockEvalContext::new(intern, cfg);
        (eval, ctx)
    });
    let mut trace_lens = Vec::new();
    for (idx, out) in outcomes.iter().enumerate() {
        match out {
            CheckOutcome::Violated(
                Violation::EvalFailure {
                    exit_code, trace, ..
                },
                _,
            ) => {
                assert_eq!(*exit_code, 75, "node {idx} expected exit 75");
                assert!(
                    trace.len() >= 3,
                    "node {idx} must preserve valid encodable prefix [0, 1, 2]"
                );
                assert_eq!(trace[0].state.0[0], Value::Int(0));
                assert_eq!(trace[1].state.0[0], Value::Int(1));
                assert_eq!(trace[2].state.0[0], Value::Int(2));
                if trace.len() == 4 {
                    assert!(
                        matches!(trace[3].state.0[0], Value::LazySet(_)),
                        "node {idx} full local trace must include terminal Nat state"
                    );
                }
                trace_lens.push(trace.len());
            }
            other => panic!("expected EvalFailure(75) on node {idx}, got {other:?}"),
        }
    }
    trace_lens.sort_unstable();
    assert_eq!(
        trace_lens,
        vec![3, 4],
        "expected remote encodable prefix (3) and origin full local trace (4)"
    );
}

#[test]
fn two_node_dynamic_lazy_sets_match_single_node_distinct_states() {
    let make_lazy_node = |reverse: bool| {
        let intern = Arc::new(InternTable::from_seeded(&["static_tag"], &[]));
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::DynamicLazySet {
                intern: Arc::clone(&intern),
                reverse_intern_order: reverse,
            },
            3,
        );
        eval.setup_standard_ops();
        let ctx = MockEvalContext::new(intern, cfg);
        (eval, ctx)
    };

    let single = run_n_node_cluster(1, 1, true, ClusterRunOptions::default(), &[0], |_| {
        make_lazy_node(false)
    });
    let two = run_n_node_cluster(2, 1, true, ClusterRunOptions::default(), &[0, 0], |nid| {
        make_lazy_node(nid == 1)
    });

    let single_distinct = match &single[0] {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected 1-node success, got {other:?}"),
    };
    assert_eq!(single_distinct, 6);
    for (idx, out) in two.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "node {idx} distinct_states mismatch"
            ),
            other => panic!("expected node {idx} success, got {other:?}"),
        }
    }
}

#[test]
fn two_node_infinite_next_with_action_property_reports_action_violation() {
    // Transitioning from `Int(2)` to `Nat` with `[][MonotoneStep]_x` fails state
    // fingerprinting (`Nat` cannot be fingerprinted -> `EvalFailure(75)`) before
    // `ACTION_PROPERTY` is evaluated, matching TLC, HIR, and AOT. The origin node
    // keeps the full 4-state local trace `[0, 1, 2, Nat]` while the remote peer
    // receives the 3-state encodable wire prefix `[0, 1, 2]`.
    let inf_outcomes =
        run_n_node_cluster(2, 1, true, ClusterRunOptions::default(), &[0, 0], |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                properties: vec!["Monotone".to_owned()],
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(MockKind::InfiniteNext { trigger_at: 2 }, 1);
            eval.setup_standard_ops();
            let ctx = MockEvalContext::new(intern, cfg);
            (eval, ctx)
        });
    let mut inf_lens = Vec::new();
    for (idx, out) in inf_outcomes.iter().enumerate() {
        match out {
            CheckOutcome::Violated(
                Violation::EvalFailure {
                    exit_code,
                    message,
                    trace,
                },
                _,
            ) => {
                assert_eq!(*exit_code, 75, "node {idx} expected exit 75");
                assert!(
                    message.contains("infinite set"),
                    "node {idx} unexpected message: {message}"
                );
                assert!(
                    trace.len() >= 3,
                    "node {idx} must preserve valid encodable prefix [0, 1, 2]"
                );
                assert_eq!(trace[0].state.0[0], Value::Int(0));
                assert_eq!(trace[1].state.0[0], Value::Int(1));
                assert_eq!(trace[2].state.0[0], Value::Int(2));
                inf_lens.push(trace.len());
            }
            other => panic!("expected EvalFailure(75) on node {idx}, got {other:?}"),
        }
    }
    inf_lens.sort_unstable();
    assert_eq!(
        inf_lens,
        vec![3, 4],
        "expected remote encodable prefix (3) and origin full local trace (4)"
    );

    // A finite unencodable next state (exceeding `MAX_CODEC_DEPTH`) evaluates `x' = x` to false
    // without erroring, reporting `ActionProperty`; the origin keeps all 4 states while the peer
    // receives the 3-state encodable prefix `[0, 1, 2]`.
    let deep_outcomes =
        run_n_node_cluster(2, 1, true, ClusterRunOptions::default(), &[0, 0], |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                properties: vec!["Monotone".to_owned()],
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(MockKind::DeepUnencodableNext { trigger_at: 2 }, 2);
            eval.setup_standard_ops();
            let ctx = MockEvalContext::new(intern, cfg);
            (eval, ctx)
        });
    let mut deep_lens = Vec::new();
    for (idx, out) in deep_outcomes.iter().enumerate() {
        match out {
            CheckOutcome::Violated(
                Violation::ActionProperty {
                    label,
                    in_init,
                    trace,
                    ..
                },
                _,
            ) => {
                assert_eq!(label, "Monotone");
                assert!(!in_init);
                assert!(
                    trace.len() >= 3,
                    "node {idx} must preserve valid encodable prefix [0, 1, 2]"
                );
                assert_eq!(trace[0].state.0[0], Value::Int(0));
                assert_eq!(trace[1].state.0[0], Value::Int(1));
                assert_eq!(trace[2].state.0[0], Value::Int(2));
                deep_lens.push(trace.len());
            }
            other => panic!("expected ActionProperty violation on node {idx}, got {other:?}"),
        }
    }
    deep_lens.sort_unstable();
    assert_eq!(
        deep_lens,
        vec![3, 4],
        "expected remote encodable prefix (3) and origin full local trace (4)"
    );
}

#[test]
fn init_invariant_and_property_assert_exit_75() {
    let make = |check_via_prop: bool| {
        move |_| {
            let intern = Arc::new(InternTable::new());
            let mut cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                ..CfgFile::default()
            };
            if check_via_prop {
                cfg.properties = vec!["AssertInitProp".to_owned()];
            } else {
                cfg.invariants = vec!["AssertInv".to_owned()];
            }
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 2,
                    wrap: false,
                    shortcut_to: None,
                    assert_at: None,
                },
                1,
            );
            eval.assert_in_inv_at = Some(0);
            eval.setup_standard_ops();
            (eval, MockEvalContext::new(intern, cfg))
        }
    };

    for check_via_prop in [false, true] {
        let outcomes = run_n_node_cluster(
            2,
            1,
            true,
            ClusterRunOptions::default(),
            &[],
            make(check_via_prop),
        );
        for (idx, outcome) in outcomes.iter().enumerate() {
            assert!(
                matches!(
                    outcome,
                    CheckOutcome::Violated(
                        Violation::AssertFailure {
                            exit_code: 75,
                            in_init: true,
                            ..
                        },
                        _
                    )
                ),
                "init {} Assert on node {idx} must report exit_code 75 with in_init: true, got {outcome:?}",
                if check_via_prop {
                    "property"
                } else {
                    "invariant"
                }
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn constraint_and_action_constraint_precedence_matches_tlc() {
    // 1. init_constr_inv: Init state pruned by CONSTRAINT BoundX (`x <= 2`) MUST still
    //    check INVARIANT BelowLimit (`x < 5`) before pruning.
    let outcomes_init = run_n_node_cluster(3, 1, false, ClusterRunOptions::default(), &[], |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            constraints: vec!["BoundX".to_owned()],
            invariants: vec!["BelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 0,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.inv_limit = Some(5);
        eval.init_override = Some(vec![
            State(Box::new([Value::Int(0)])),
            State(Box::new([Value::Int(5)])),
        ]);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    });
    for (node_id, out) in outcomes_init.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    Violation::Invariant { name, in_init: true, trace },
                    _
                ) if name == "BelowLimit" && trace.len() == 1 && trace[0].state.0[0] == Value::Int(5)
            ),
            "node {node_id} expected init Invariant BelowLimit on x=5 before BoundX prunes it, got {out:?}"
        );
    }

    // 2. state_constr_inv: Next state pruned by CONSTRAINT BoundX (`x <= 2`) MUST still
    //    check INVARIANT BelowLimit (`x < 3`) before pruning.
    let outcomes_state = run_n_node_cluster(3, 1, false, ClusterRunOptions::default(), &[], |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            constraints: vec!["BoundX".to_owned()],
            invariants: vec!["BelowLimit".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 3,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.inv_limit = Some(3);
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    });
    for (node_id, out) in outcomes_state.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    Violation::Invariant { name, in_init: false, trace },
                    _
                ) if name == "BelowLimit" && trace.last().unwrap().state.0[0] == Value::Int(3)
            ),
            "node {node_id} expected Invariant BelowLimit on x=3 before BoundX prunes it, got {out:?}"
        );
    }

    // 3. act_constr_prop: Transition (1 -> -2) pruned by ACTION_CONSTRAINT ForbidJump
    //    MUST still check action PROPERTY Monotone (`x' >= x`) before pruning.
    let outcomes_prop = run_n_node_cluster(3, 1, false, ClusterRunOptions::default(), &[], |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            action_constraints: vec!["ForbidJump".to_owned()],
            properties: vec!["Monotone".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 3,
                wrap: false,
                shortcut_to: Some((1, -2)),
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    });
    for (node_id, out) in outcomes_prop.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    Violation::ActionProperty { label, in_init: false, trace, .. },
                    _
                ) if label == "Monotone" && trace.last().unwrap().state.0[0] == Value::Int(-2)
            ),
            "node {node_id} expected ActionProperty Monotone on (1 -> -2) before ForbidJump prunes it, got {out:?}"
        );
    }

    // 4. act_constr_inv: Transition (1 -> 5) pruned by ACTION_CONSTRAINT ForbidJump
    //    MUST still check INVARIANT BelowLimit (`x < 5`) before pruning.
    let outcomes_ac_inv =
        run_n_node_cluster(3, 1, false, ClusterRunOptions::default(), &[], |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                action_constraints: vec!["ForbidJump".to_owned()],
                invariants: vec!["BelowLimit".to_owned()],
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 2,
                    wrap: false,
                    shortcut_to: Some((1, 5)),
                    assert_at: None,
                },
                1,
            );
            eval.inv_limit = Some(5);
            eval.setup_standard_ops();
            (eval, MockEvalContext::new(intern, cfg))
        });
    for (node_id, out) in outcomes_ac_inv.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    Violation::Invariant { name, in_init: false, trace },
                    _
                ) if name == "BelowLimit" && trace.last().unwrap().state.0[0] == Value::Int(5)
            ),
            "node {node_id} expected Invariant BelowLimit on x=5 before ForbidJump prunes (1 -> 5), got {out:?}"
        );
    }

    // 5. act_constr_deadlock vs genuine 0-successor Deadlock:
    //    When Next produces 0 transitions (shortcut_to: None at x=1), Deadlock still fires.
    let outcomes_dl = run_n_node_cluster(3, 1, true, ClusterRunOptions::default(), &[], |_| {
        let intern = Arc::new(InternTable::new());
        let cfg = CfgFile {
            specification: Some("Spec".to_owned()),
            action_constraints: vec!["ForbidJump".to_owned()],
            ..CfgFile::default()
        };
        let mut eval = MockEvaluator::new(
            MockKind::Counter {
                max_n: 1,
                wrap: false,
                shortcut_to: None,
                assert_at: None,
            },
            1,
        );
        eval.setup_standard_ops();
        (eval, MockEvalContext::new(intern, cfg))
    });
    for (node_id, out) in outcomes_dl.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::Deadlock { trace }, _) if trace.len() == 2
            ),
            "node {node_id} expected genuine 0-successor Deadlock at x=1, got {out:?}"
        );
    }
}

#[test]
fn two_node_dynamic_str_diamond_deduplicates_across_opposite_intern_orders() {
    let make_diamond_node =
        |intern: Arc<InternTable>,
         reverse: bool,
         join_barrier: Option<(Arc<AtomicBool>, Arc<Barrier>)>| {
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(
                MockKind::DynamicStrings {
                    intern: Arc::clone(&intern),
                    max_n: -8,
                    reverse_intern_order: reverse,
                    violate_at: None,
                    join_barrier,
                },
                4,
            );
            eval.setup_standard_ops();
            (eval, MockEvalContext::new(intern, cfg))
        };

    let single = run_n_node_cluster(1, 1, false, ClusterRunOptions::default(), &[0], |_| {
        make_diamond_node(
            Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
            false,
            None,
        )
    });

    let probe_intern = InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[]);
    let static_tag = pick_node1_static_tag(&probe_intern);
    let mut owners = [false; 2];
    for branch in -8..0 {
        let s = State(Box::new([
            Value::Int(branch),
            Value::Str(static_tag),
            Value::AtomSet(0),
            Value::make_record(vec![]),
        ]));
        let owner = usize::try_from(s.fingerprint128().unwrap() % 2).unwrap();
        owners[owner] = true;
    }
    assert!(
        owners[0] && owners[1],
        "both nodes must own at least one initial branch before entering the barrier"
    );

    let diamond_interns = [
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
        Arc::new(InternTable::from_seeded(DYNAMIC_TEST_STATIC_TAGS, &[])),
    ];
    let barrier = Arc::new(Barrier::new(2));
    let barriers = [
        (Arc::new(AtomicBool::new(false)), Arc::clone(&barrier)),
        (Arc::new(AtomicBool::new(false)), Arc::clone(&barrier)),
    ];
    let two = run_n_node_cluster(2, 1, false, ClusterRunOptions::default(), &[0, 0], |nid| {
        make_diamond_node(
            Arc::clone(&diamond_interns[nid]),
            nid == 1,
            Some(barriers[nid].clone()),
        )
    });
    let single_distinct = match &single[0] {
        CheckOutcome::Success(s) => s.distinct_states,
        other => panic!("expected 1-node diamond success, got {other:?}"),
    };
    assert_eq!(single_distinct, 9);
    for (idx, out) in two.iter().enumerate() {
        match out {
            CheckOutcome::Success(s) => assert_eq!(
                s.distinct_states, single_distinct,
                "diamond node {idx} distinct_states mismatch"
            ),
            other => panic!("expected diamond node {idx} success, got {other:?}"),
        }
    }
    assert_ne!(
        diamond_interns[0].lookup_str("dyn_alpha"),
        diamond_interns[1].lookup_str("dyn_alpha"),
        "diamond nodes must assign distinct dynamic StrIds to dyn_alpha"
    );
}

#[test]
fn symmetry_shortcut_preserves_unpermuted_parent_chain() {
    let viol = run_n_node_cluster(
        3,
        1,
        false,
        ClusterRunOptions::default(),
        &[],
        make_sym_fixture(Some(4), false),
    );
    let (eval, ctx) = make_sym_fixture(Some(4), false)(0);
    let CheckOutcome::Violated(Violation::Invariant { trace, .. }, _) = &viol[0] else {
        panic!("expected symmetry violation, got {:?}", viol[0]);
    };
    assert_eq!(trace.len(), 5);
    verify_valid_trace(&eval, &ctx, trace);
}

#[test]
fn cluster_supports_alias_and_rejects_temporal_alias() {
    let intern = Arc::new(InternTable::from_seeded(&[], &[]));
    let mut eval = MockEvaluator::new(
        MockKind::Counter {
            max_n: 3,
            wrap: false,
            shortcut_to: None,
            assert_at: None,
        },
        1,
    );
    eval.setup_standard_ops();
    eval.add_op(
        "Alias",
        OpLevel::State,
        HirExpr::StateVar {
            var: VarId(0),
            span: Span::default(),
        },
    );
    eval.add_op(
        "TemporalAlias",
        OpLevel::Temporal,
        HirExpr::Eventually(Box::new(HirExpr::Bool(true)), Span::default()),
    );

    // Valid state-level ALIAS succeeds across 2 cluster nodes.
    let ok_outcomes =
        run_n_node_cluster(2, 4, false, ClusterRunOptions::default(), &[0, 0], |_| {
            let mut node_eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 3,
                    wrap: false,
                    shortcut_to: None,
                    assert_at: None,
                },
                1,
            );
            node_eval.setup_standard_ops();
            node_eval.add_op(
                "Alias",
                OpLevel::State,
                HirExpr::StateVar {
                    var: VarId(0),
                    span: Span::default(),
                },
            );
            (
                node_eval,
                MockEvalContext::new(
                    Arc::clone(&intern),
                    CfgFile {
                        specification: Some("Spec".to_owned()),
                        alias: Some("Alias".to_owned()),
                        ..CfgFile::default()
                    },
                ),
            )
        });
    for out in ok_outcomes {
        assert!(
            matches!(out, CheckOutcome::Success(ref s) if s.distinct_states == 4),
            "expected multi-node ALIAS success, got {out:?}"
        );
    }

    // Temporal-level ALIAS is rejected cleanly with ConfigError (exit 151).
    let bad_ctx = MockEvalContext::new(
        intern,
        CfgFile {
            specification: Some("Spec".to_owned()),
            alias: Some("TemporalAlias".to_owned()),
            ..CfgFile::default()
        },
    );
    let run_cfg = base_run_cfg(vec!["127.0.0.1:0".to_owned()], 0, 4);
    let out = eistla_cluster::run_cluster(&eval, &bad_ctx, &run_cfg);
    assert!(
        matches!(out, CheckOutcome::ConfigError(ref message) if message.contains("ALIAS")),
        "cluster must reject temporal ALIAS with ConfigError, got {out:?}"
    );
}

fn pick_tag_for_owner(deep: &Value, num_nodes: usize, want_owner: usize) -> i64 {
    (1..=1024)
        .find(|&tag| {
            let s = State(Box::new([Value::Int(tag), deep.clone()]));
            eistla_cluster::owner_for_fp(s.fingerprint128().unwrap(), num_nodes) == want_owner
        })
        .expect("found tag matching desired partition owner")
}

#[test]
fn local_owned_deep_init_and_next_fail_with_exit_75() {
    let deep = make_deep_seq(260);
    let init_fp = State(Box::new([Value::Int(0), Value::Int(0)]))
        .fingerprint128()
        .unwrap();
    let init_owner = eistla_cluster::owner_for_fp(init_fp, 2);
    let deep_tag = pick_tag_for_owner(&deep, 2, init_owner);
    let fail_tag = (10_000..=10_128)
        .find(|&t| {
            let s = State(Box::new([Value::Int(t), Value::Int(0)]));
            eistla_cluster::owner_for_fp(s.fingerprint128().unwrap(), 2) != init_owner
        })
        .expect("found remote-owned fail_tag");

    let succ_outcomes =
        run_n_node_cluster(2, 1, false, ClusterRunOptions::default(), &[0, 0], |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                invariants: vec!["BelowLimit".to_owned()],
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(MockKind::DeepOwnedNext { deep_tag, fail_tag }, 2);
            eval.inv_limit = Some(5_000);
            eval.setup_standard_ops();
            (eval, MockEvalContext::new(intern, cfg))
        });
    let mut succ_lens = Vec::new();
    for (idx, out) in succ_outcomes.iter().enumerate() {
        match out {
            CheckOutcome::Violated(
                Violation::EvalFailure {
                    exit_code: 75,
                    trace,
                    ..
                },
                _,
            ) => {
                assert!(
                    !trace.is_empty(),
                    "node {idx} expected local-owned deep successor EvalFailure(75) with at least 1-state prefix, got {out:?}"
                );
                succ_lens.push(trace.len());
            }
            _ => panic!(
                "node {idx} expected local-owned deep successor EvalFailure(75), got {out:?}"
            ),
        }
    }
    succ_lens.sort_unstable();
    assert_eq!(
        succ_lens,
        vec![1, 2],
        "expected remote encodable prefix (1) and origin full local trace (2)"
    );

    let init_tag = pick_tag_for_owner(&deep, 2, 0);
    let init_state = State(Box::new([Value::Int(init_tag), deep]));
    let init_outcomes =
        run_n_node_cluster(2, 1, false, ClusterRunOptions::default(), &[0, 0], |_| {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 2,
                    wrap: false,
                    shortcut_to: None,
                    assert_at: None,
                },
                2,
            );
            eval.init_override = Some(vec![init_state.clone()]);
            eval.setup_standard_ops();
            (eval, MockEvalContext::new(intern, cfg))
        });
    for (idx, out) in init_outcomes.iter().enumerate() {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(Violation::EvalFailure { exit_code: 75, .. }, _)
            ),
            "node {idx} expected local-owned deep init EvalFailure(75), got {out:?}"
        );
    }
}

#[test]
fn fatal_error_with_open_peer_streams_shuts_down_without_deadlock() {
    let (listeners, addrs) = bind_ephemeral_listeners(3);
    let mut it = listeners.into_iter();
    let l0 = it.next().unwrap();
    let l1 = it.next().unwrap();
    let l2 = it.next().unwrap();
    l1.set_nonblocking(true).unwrap();

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mock1 = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let tl = tokio::net::TcpListener::from_std(l1).unwrap();
            let svc = eistla_cluster::proto::cluster_service_server::ClusterServiceServer::new(
                MockPeerAbortServer {
                    node_id: 1,
                    num_nodes: 3,
                    fatal_error: "simulated peer fatal abort".to_owned(),
                },
            );
            let _ = tonic::transport::Server::builder()
                .add_service(svc)
                .serve_with_incoming_shutdown(
                    tokio_stream::wrappers::TcpListenerStream::new(tl),
                    async move {
                        let _ = stop_rx.await;
                    },
                )
                .await;
        });
    });

    let spawn_real = |node_id: usize, listener: TcpListener, tx: std::sync::mpsc::Sender<_>| {
        let addrs_c = addrs.clone();
        std::thread::spawn(move || {
            let intern = Arc::new(InternTable::new());
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                ..CfgFile::default()
            };
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 5,
                    wrap: true,
                    shortcut_to: None,
                    assert_at: None,
                },
                1,
            );
            eval.setup_standard_ops();
            let ctx = MockEvalContext::new(intern, cfg);
            let mut run_cfg = base_run_cfg(addrs_c, node_id, 1);
            run_cfg.check_deadlock = false;
            let out = run_cluster_with_listener(
                &eval,
                &ctx,
                &run_cfg,
                listener,
                ClusterRunOptions {
                    handshake_timeout: Duration::from_secs(3),
                    ..ClusterRunOptions::default()
                },
            );
            let _ = tx.send((node_id, out));
        })
    };

    let (tx, rx) = std::sync::mpsc::channel();
    let t0 = spawn_real(0, l0, tx.clone());
    let t2 = spawn_real(2, l2, tx);

    let started = std::time::Instant::now();
    let first = rx
        .recv_timeout(Duration::from_secs(6))
        .expect("node shut down without fatal-error stream deadlock");
    let second = rx
        .recv_timeout(Duration::from_secs(6))
        .expect("second node shut down without fatal-error stream deadlock");
    let elapsed = started.elapsed();

    let _ = stop_tx.send(());
    let _ = t0.join();
    let _ = t2.join();
    let _ = mock1.join();

    assert!(
        elapsed < Duration::from_secs(5),
        "3-node fatal error shutdown with open peer streams took too long: {elapsed:?}"
    );
    for (node_id, outcome) in [first, second] {
        assert!(
            matches!(outcome, CheckOutcome::ConfigError(ref msg) if msg.contains("simulated peer fatal abort")),
            "node {node_id} expected ConfigError with peer fatal message, got {outcome:?}"
        );
    }
}

#[test]
fn m4_2_config_hash_mismatch_rejects_handshake() {
    let outcomes = run_n_node_cluster(
        2,
        4,
        false,
        ClusterRunOptions {
            handshake_timeout: Duration::from_secs(3),
            ..ClusterRunOptions::default()
        },
        &[0, 0],
        |node_id| {
            let intern = Arc::new(InternTable::new());
            let mut eval = MockEvaluator::new(
                MockKind::Counter {
                    max_n: 4,
                    wrap: true,
                    shortcut_to: None,
                    assert_at: None,
                },
                1,
            );
            eval.setup_standard_ops();
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                invariants: if node_id == 0 {
                    vec!["TypeOK".to_owned()]
                } else {
                    Vec::new()
                },
                ..CfgFile::default()
            };
            let ctx = MockEvalContext::new(intern, cfg);
            (eval, ctx)
        },
    );

    assert_eq!(outcomes.len(), 2);
    for (node_id, outcome) in outcomes.into_iter().enumerate() {
        assert!(
            matches!(outcome, CheckOutcome::ConfigError(ref msg) if msg.contains("config_hash mismatch") || msg.contains("mismatch") || msg.contains("handshake")),
            "node {node_id} expected ConfigError on config_hash mismatch, got {outcome:?}"
        );
    }
}

#[test]
fn m4_2_mid_bfs_violation_returns_global_cluster_totals() {
    let outcomes = run_n_node_cluster(
        3,
        2,
        false,
        ClusterRunOptions {
            handshake_timeout: Duration::from_secs(3),
            ..ClusterRunOptions::default()
        },
        &[0, 0, 0],
        |_node_id| {
            let intern = Arc::new(InternTable::new());
            let tag_str = intern.intern_str("grid");
            let mut eval = MockEvaluator::new(
                MockKind::Grid {
                    max_x: 6,
                    max_y: 3,
                    wrap: false,
                    tag_str,
                },
                3,
            );
            eval.inv_limit = Some(5);
            eval.setup_standard_ops();
            let cfg = CfgFile {
                specification: Some("Spec".to_owned()),
                invariants: vec!["BelowLimit".to_owned()],
                ..CfgFile::default()
            };
            let ctx = MockEvalContext::new(intern, cfg);
            (eval, ctx)
        },
    );

    assert_eq!(outcomes.len(), 3);
    let mut observed_stats = Vec::new();
    for (node_id, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            CheckOutcome::Violated(Violation::Invariant { name, .. }, stats) => {
                assert_eq!(
                    name, "BelowLimit",
                    "node {node_id} expected BelowLimit violation"
                );
                assert!(
                    stats.distinct_states >= 5,
                    "node {node_id} expected global distinct_states >= 5 on mid-BFS violation, got {stats:?}"
                );
                assert!(
                    stats.states_generated >= stats.distinct_states,
                    "node {node_id} expected generated >= distinct, got {stats:?}"
                );
                observed_stats.push((stats.distinct_states, stats.states_generated));
            }
            other => panic!("node {node_id} expected Violated, got {other:?}"),
        }
    }
    assert!(
        observed_stats.windows(2).all(|w| w[0] == w[1]),
        "all cluster nodes should agree on global ClusterTotals: {observed_stats:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter19c_handshake_abort_holds_server_open_for_checkpoint_and_dump() {
    use eistla_cluster::proto::cluster_service_client::ClusterServiceClient;
    use eistla_cluster::proto::{Empty, QuiescenceProbe, ViolationKind, ViolationNotice};
    use eistla_ir::DumpConfig;

    let (listeners, addrs) = bind_ephemeral_listeners(3);
    let mut it = listeners.into_iter();
    let coord_listener = it.next().unwrap();
    let node1_listener = it.next().unwrap();
    let stalled_listener2 = it.next().unwrap();
    coord_listener.set_nonblocking(true).unwrap();

    let tmp_dir =
        std::env::temp_dir().join(format!("eistla_iter19c_hs_abort_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let addr1_url = format!("http://{}", addrs[1]);
    let coord_handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let tokio_listener = tokio::net::TcpListener::from_std(coord_listener).unwrap();
            let svc = eistla_cluster::proto::cluster_service_server::ClusterServiceServer::new(
                MockPeerAbortServer {
                    node_id: 0,
                    num_nodes: 3,
                    fatal_error: String::new(),
                },
            );
            let server = tokio::spawn(async move {
                let _ = tonic::transport::Server::builder()
                    .add_service(svc)
                    .serve_with_incoming_shutdown(
                        tokio_stream::wrappers::TcpListenerStream::new(tokio_listener),
                        async move {
                            let _ = stop_rx.await;
                        },
                    )
                    .await;
            });

            // Connect to node 1 while node 1 is still stalled in handshake with node 2.
            let mut client = loop {
                if let Ok(c) = ClusterServiceClient::connect(addr1_url.clone()).await {
                    break c;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            };

            // Give node 1 a moment to enter handshake_all_peers and wait on node 2.
            tokio::time::sleep(Duration::from_millis(50)).await;

            client
                .report_violation(ViolationNotice {
                    origin_node: 0,
                    kind: ViolationKind::Invariant as i32,
                    name_or_label: "EarlyInv".to_owned(),
                    in_init: true,
                    keep_running: false,
                    ..ViolationNotice::default()
                })
                .await
                .expect("report_violation to node 1 must succeed");

            // Wait long enough for node 1's connect_and_handshake(2) to abort and enter
            // run_with_runtime's handshake-abort teardown path.
            tokio::time::sleep(Duration::from_millis(150)).await;

            // Node 1 must STILL keep its gRPC server open for checkpoint and dump barriers!
            let mut chk_stream = client
                .stream_checkpoint_shard(Empty {})
                .await
                .expect("stream_checkpoint_shard must not fail with Connection refused")
                .into_inner();
            while chk_stream
                .message()
                .await
                .expect("checkpoint shard stream error")
                .is_some()
            {}

            let mut dump_stream = client
                .stream_dump_shard(Empty {})
                .await
                .expect("stream_dump_shard must not fail with Connection refused")
                .into_inner();
            while dump_stream
                .message()
                .await
                .expect("dump shard stream error")
                .is_some()
            {}

            // Now finalize node 1 so it closes server_task cleanly.
            client
                .query_quiescence(QuiescenceProbe {
                    epoch: u64::MAX,
                    finalize: true,
                    ..QuiescenceProbe::default()
                })
                .await
                .expect("finalize query_quiescence to node 1 must succeed");

            let _ = stop_tx.send(());
            let _ = server.await;
        });
    });

    let intern = Arc::new(InternTable::new());
    let cfg = CfgFile {
        specification: Some("Spec".to_owned()),
        ..CfgFile::default()
    };
    let mut eval = MockEvaluator::new(
        MockKind::Counter {
            max_n: 3,
            wrap: true,
            shortcut_to: None,
            assert_at: None,
        },
        1,
    );
    eval.setup_standard_ops();
    let ctx = MockEvalContext::new(intern, cfg);
    let mut run_cfg = base_run_cfg(addrs, 1, 1);
    run_cfg.check_deadlock = false;
    run_cfg.checkpoint_mins = Some(0);
    run_cfg.metadir = Some(tmp_dir.clone());
    run_cfg.dump = Some(DumpConfig {
        path: tmp_dir.join("dump.dot"),
        is_dot: true,
        action_labels: false,
        colorize: false,
        snapshot: false,
    });

    let outcome = run_cluster_with_listener(
        &eval,
        &ctx,
        &run_cfg,
        node1_listener,
        ClusterRunOptions {
            handshake_timeout: Duration::from_secs(5),
            ..ClusterRunOptions::default()
        },
    );
    drop(stalled_listener2);
    coord_handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        matches!(
            outcome,
            CheckOutcome::Violated(Violation::Invariant { ref name, .. }, _) if name == "EarlyInv"
        ),
        "expected EarlyInv violation outcome, got {outcome:?}"
    );
}
