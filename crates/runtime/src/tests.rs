//! Comprehensive tests for `eistla_runtime`: `FpSet128`, `SymmetryGroup`,
//! `RuntimeContext`, `HirEvaluator`, parallel `bfs`, `liveness`, `simulate`, and `cli`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use eistla_ir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CfgFile, CfgValue,
    CheckOutcome, CheckStats, CompiledSpec, ConstBinding, ConstDecl, ConstId, EvalContext,
    EvalErrorKind, ExceptStep, ExceptUpdate, ExternId, ExternModuleDecl, HirExpr, InternTable,
    LocalId, LocalOpDef, ModuleId, OpBody, OpDef, OpId, OpLevel, OpParam, RunConfig, RunMode, Span,
    SpecEvaluator, State, StrId, TraceState, UnaryOp, Value, VarDecl, VarId,
};

use crate::bfs::run_bfs;
use crate::cli::{format_outcome_and_exit_code, parse_cli_args, run_checker};
use crate::eval::{HirEvaluator, RuntimeContext, floor_div, tla_mod};
use crate::fpset::FpSet128;
use crate::liveness::{StateGraph, check_liveness};
use crate::simulate::{derive_worker_rngs, run_simulate};
use crate::symmetry::SymmetryGroup;

const fn sp(line: u32) -> Span {
    Span::new(ModuleId(0), line, 1, line, 20)
}

fn default_run_cfg(mode: RunMode) -> RunConfig {
    RunConfig {
        mode,
        workers: 1,
        seed: 1,
        fp_index: 0,
        check_deadlock: false,
        tool_mode: false,
        lncheck: "final".to_owned(),
        cluster: None,
        work_dir: PathBuf::from("."),
        config_path: PathBuf::from("Spec.cfg"),
        root_module: "Spec".to_owned(),
    }
}

/// Builds a `CompiledSpec` fixture mirroring `Counter.tla` (`Max`, `n`, `Init`,
/// `Incr`, `Wrap`, `Next`, `Spec`, `FairSpec`, `StopSpec`, `CheckedIncr`,
/// `AssertSpec`, `TypeOK`, `NonNegative`, `BelowThree`, `StartsAtOne`,
/// `AssertBelowThree`, `StepsByOneOrWraps`, `NeverDecreases`, `MonotoneSpec`,
/// `AlwaysBelowThree`, `EventuallyMax`, `AlwaysEventuallyZero`, `ASSUME`).
struct CounterFixture {
    spec: Arc<CompiledSpec>,
}

impl CounterFixture {
    #[allow(clippy::too_many_lines)]
    fn new() -> Self {
        let var_n = VarId(0);
        let const_max = ConstId(0);

        let op_max = OpId(0);
        let op_init = OpId(1);
        let op_incr = OpId(2);
        let op_wrap = OpId(3);
        let op_next = OpId(4);
        let op_spec = OpId(5);
        let op_fair_spec = OpId(6);
        let op_stop_spec = OpId(7);
        let op_checked_incr = OpId(8);
        let op_assert_spec = OpId(9);
        let op_type_ok = OpId(10);
        let op_non_neg = OpId(11);
        let op_below_three = OpId(12);
        let op_starts_at_one = OpId(13);
        let op_assert_below_three = OpId(14);
        let op_steps_wrap = OpId(15);
        let op_never_dec = OpId(16);
        let op_monotone = OpId(17);
        let op_always_below_three = OpId(18);
        let op_eventually_max = OpId(19);
        let op_always_ev_zero = OpId(20);
        let op_limit = OpId(21);

        let n_expr = HirExpr::StateVar {
            var: var_n,
            span: sp(12),
        };
        let n_prime = HirExpr::Prime(Box::new(n_expr.clone()), sp(16));
        let max_expr = HirExpr::Const {
            cid: const_max,
            op: op_max,
            span: sp(8),
        };

        let make_op = |id: OpId, name: &str, level: OpLevel, line: u32, body: OpBody| OpDef {
            id,
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp(line),
            body,
            overridable: true,
        };

        let ops = vec![
            make_op(
                op_max,
                "Max",
                OpLevel::Constant,
                8,
                OpBody::Constant(const_max),
            ),
            make_op(
                op_init,
                "Init",
                OpLevel::State,
                14,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(n_expr.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(14),
                }),
            ),
            make_op(
                op_incr,
                "Incr",
                OpLevel::Action,
                16,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(n_expr.clone()),
                            rhs: Box::new(max_expr.clone()),
                            span: sp(16),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n_prime.clone()),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(n_expr.clone()),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(16),
                            }),
                            span: sp(16),
                        },
                    ],
                    sp(16),
                )),
            ),
            make_op(
                op_wrap,
                "Wrap",
                OpLevel::Action,
                18,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n_expr.clone()),
                            rhs: Box::new(max_expr.clone()),
                            span: sp(18),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n_prime.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(18),
                        },
                    ],
                    sp(18),
                )),
            ),
            make_op(
                op_next,
                "Next",
                OpLevel::Action,
                20,
                OpBody::Expr(HirExpr::Or(
                    vec![
                        HirExpr::OpCall {
                            op: op_incr,
                            args: Vec::new(),
                            span: sp(20),
                        },
                        HirExpr::OpCall {
                            op: op_wrap,
                            args: Vec::new(),
                            span: sp(20),
                        },
                    ],
                    sp(20),
                )),
            ),
            make_op(
                op_spec,
                "Spec",
                OpLevel::Temporal,
                23,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_init,
                            args: Vec::new(),
                            span: sp(23),
                        },
                        HirExpr::BoxAction {
                            action: Box::new(HirExpr::OpCall {
                                op: op_next,
                                args: Vec::new(),
                                span: sp(23),
                            }),
                            vars: Box::new(n_expr.clone()),
                            span: sp(23),
                        },
                    ],
                    sp(23),
                )),
            ),
            make_op(
                op_fair_spec,
                "FairSpec",
                OpLevel::Temporal,
                26,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_spec,
                            args: Vec::new(),
                            span: sp(26),
                        },
                        HirExpr::WeakFairness {
                            vars: Box::new(n_expr.clone()),
                            action: Box::new(HirExpr::OpCall {
                                op: op_next,
                                args: Vec::new(),
                                span: sp(26),
                            }),
                            span: sp(26),
                        },
                    ],
                    sp(26),
                )),
            ),
            make_op(
                op_stop_spec,
                "StopSpec",
                OpLevel::Temporal,
                29,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_init,
                            args: Vec::new(),
                            span: sp(29),
                        },
                        HirExpr::BoxAction {
                            action: Box::new(HirExpr::OpCall {
                                op: op_incr,
                                args: Vec::new(),
                                span: sp(29),
                            }),
                            vars: Box::new(n_expr.clone()),
                            span: sp(29),
                        },
                    ],
                    sp(29),
                )),
            ),
            make_op(
                op_checked_incr,
                "CheckedIncr",
                OpLevel::Action,
                32,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(n_expr.clone()),
                            rhs: Box::new(max_expr.clone()),
                            span: sp(32),
                        },
                        HirExpr::Builtin {
                            op: BuiltinOp::Assert,
                            args: vec![
                                HirExpr::BinOp {
                                    op: BinOp::Lt,
                                    lhs: Box::new(n_expr.clone()),
                                    rhs: Box::new(HirExpr::Int(3)),
                                    span: sp(32),
                                },
                                HirExpr::Str(StrId(0)),
                            ],
                            span: sp(32),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n_prime.clone()),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(n_expr.clone()),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(32),
                            }),
                            span: sp(32),
                        },
                    ],
                    sp(32),
                )),
            ),
            make_op(
                op_assert_spec,
                "AssertSpec",
                OpLevel::Temporal,
                34,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_init,
                            args: Vec::new(),
                            span: sp(34),
                        },
                        HirExpr::BoxAction {
                            action: Box::new(HirExpr::OpCall {
                                op: op_checked_incr,
                                args: Vec::new(),
                                span: sp(34),
                            }),
                            vars: Box::new(n_expr.clone()),
                            span: sp(34),
                        },
                    ],
                    sp(34),
                )),
            ),
            make_op(
                op_type_ok,
                "TypeOK",
                OpLevel::State,
                40,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(n_expr.clone()),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(0)),
                        rhs: Box::new(max_expr.clone()),
                        span: sp(40),
                    }),
                    span: sp(40),
                }),
            ),
            make_op(
                op_non_neg,
                "NonNegative",
                OpLevel::State,
                43,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Ge,
                    lhs: Box::new(n_expr.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(43),
                }),
            ),
            make_op(
                op_below_three,
                "BelowThree",
                OpLevel::State,
                46,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(n_expr.clone()),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp(46),
                }),
            ),
            make_op(
                op_starts_at_one,
                "StartsAtOne",
                OpLevel::State,
                49,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Ge,
                    lhs: Box::new(n_expr.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(49),
                }),
            ),
            make_op(
                op_assert_below_three,
                "AssertBelowThree",
                OpLevel::State,
                52,
                OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(n_expr.clone()),
                            rhs: Box::new(HirExpr::Int(3)),
                            span: sp(52),
                        },
                        HirExpr::Str(StrId(0)),
                    ],
                    span: sp(52),
                }),
            ),
            make_op(
                op_steps_wrap,
                "StepsByOneOrWraps",
                OpLevel::Temporal,
                58,
                OpBody::Expr(HirExpr::BoxAction {
                    action: Box::new(HirExpr::Or(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(n_prime.clone()),
                                rhs: Box::new(HirExpr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(n_expr.clone()),
                                    rhs: Box::new(HirExpr::Int(1)),
                                    span: sp(58),
                                }),
                                span: sp(58),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(n_prime.clone()),
                                rhs: Box::new(HirExpr::Int(0)),
                                span: sp(58),
                            },
                        ],
                        sp(58),
                    )),
                    vars: Box::new(n_expr.clone()),
                    span: sp(58),
                }),
            ),
            make_op(
                op_never_dec,
                "NeverDecreases",
                OpLevel::Temporal,
                61,
                OpBody::Expr(HirExpr::BoxAction {
                    action: Box::new(HirExpr::BinOp {
                        op: BinOp::Ge,
                        lhs: Box::new(n_prime),
                        rhs: Box::new(n_expr.clone()),
                        span: sp(61),
                    }),
                    vars: Box::new(n_expr.clone()),
                    span: sp(61),
                }),
            ),
            make_op(
                op_monotone,
                "MonotoneSpec",
                OpLevel::Temporal,
                66,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_init,
                            args: Vec::new(),
                            span: sp(66),
                        },
                        HirExpr::OpCall {
                            op: op_never_dec,
                            args: Vec::new(),
                            span: sp(66),
                        },
                    ],
                    sp(66),
                )),
            ),
            make_op(
                op_always_below_three,
                "AlwaysBelowThree",
                OpLevel::Temporal,
                70,
                OpBody::Expr(HirExpr::Always(
                    Box::new(HirExpr::OpCall {
                        op: op_below_three,
                        args: Vec::new(),
                        span: sp(70),
                    }),
                    sp(70),
                )),
            ),
            make_op(
                op_eventually_max,
                "EventuallyMax",
                OpLevel::Temporal,
                73,
                OpBody::Expr(HirExpr::Eventually(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(n_expr.clone()),
                        rhs: Box::new(max_expr.clone()),
                        span: sp(73),
                    }),
                    sp(73),
                )),
            ),
            make_op(
                op_always_ev_zero,
                "AlwaysEventuallyZero",
                OpLevel::Temporal,
                76,
                OpBody::Expr(HirExpr::Always(
                    Box::new(HirExpr::Eventually(
                        Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n_expr),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(76),
                        }),
                        sp(76),
                    )),
                    sp(76),
                )),
            ),
            make_op(
                op_limit,
                "Limit",
                OpLevel::Constant,
                77,
                OpBody::Expr(HirExpr::Int(4)),
            ),
        ];

        let assume = AssumeDef {
            name: Some("MaxIsPositive".to_owned()),
            expr: HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(max_expr.clone()),
                        rhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                        span: sp(10),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(max_expr),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(10),
                    },
                ],
                sp(10),
            ),
            span: sp(10),
        };

        let spec = Arc::new(CompiledSpec {
            root_module: "Counter".to_owned(),
            module_names: vec!["Counter".to_owned()],
            strings: vec!["counter reached 3".to_owned()],
            vars: vec![VarDecl {
                id: var_n,
                name: "n".to_owned(),
                span: sp(12),
            }],
            constants: vec![ConstDecl {
                id: const_max,
                op_id: op_max,
                name: "Max".to_owned(),
                span: sp(8),
            }],
            declared_atoms: Vec::new(),
            ops,
            assumes: vec![assume],
            extern_modules: Vec::new(),
            default_init: Some(op_init),
            default_next: Some(op_next),
            default_spec: Some(op_spec),
        });
        Self { spec }
    }

    fn run(&self, cfg: CfgFile, run_cfg: &RunConfig) -> (CheckOutcome, i32, String) {
        let eval = HirEvaluator::new(Arc::clone(&self.spec));
        let ctx = RuntimeContext::new(Arc::clone(&self.spec), cfg, [], run_cfg.seed).unwrap();
        let outcome = run_checker(&eval, &ctx, run_cfg, None);
        let (code, output) = format_outcome_and_exit_code(&outcome, &eval, &ctx, run_cfg);
        (outcome, code, output)
    }
}

fn counter_cfg(spec_name: &str, max_val: CfgValue) -> CfgFile {
    CfgFile {
        specification: Some(spec_name.to_owned()),
        constants: vec![ConstBinding::Assign {
            lhs: "Max".to_owned(),
            value: max_val,
            line: 2,
        }],
        ..CfgFile::default()
    }
}

// ============================================================================
// 1. FpSet128 tests: concurrency, dynamic resize, zero-fp, bit-truncation
// ============================================================================

#[test]
fn fpset128_zero_fp_and_bit_truncation_mutation_checks() {
    let set = FpSet128::with_shard_capacity(4);
    assert_eq!(set.len(), 0);
    assert!(set.is_empty());

    // Zero fingerprint stored in separate AtomicBool.
    assert!(set.insert(0));
    assert!(!set.insert(0));
    assert!(set.contains(0));
    assert_eq!(set.len(), 1);

    // Distinct 128-bit fingerprints sharing identical low 64 bits (detects u128->u64 truncation).
    let fp_a: u128 = (1u128 << 64) | 0xdead_beef_cafe_babe;
    let fp_b: u128 = (2u128 << 64) | 0xdead_beef_cafe_babe;
    let fp_c: u128 = 0xdead_beef_cafe_babe;
    assert!(set.insert(fp_a));
    assert!(set.insert(fp_b));
    assert!(set.insert(fp_c));
    assert!(!set.insert(fp_a));
    assert!(!set.insert(fp_b));
    assert!(!set.insert(fp_c));

    // Distinct 128-bit fingerprints sharing identical high 64 bits.
    let fp_d: u128 = (0xfeed_face_u128 << 64) | 1;
    let fp_e: u128 = (0xfeed_face_u128 << 64) | 2;
    assert!(set.insert(fp_d));
    assert!(set.insert(fp_e));

    // Single bit flip at bit 0, 63, 64, 127.
    let fp_hi_bit: u128 = (1u128 << 127) | 1;
    assert!(set.insert(1));
    assert!(set.insert(fp_hi_bit));
    assert!(set.insert(u128::MAX));
    assert!(set.contains(u128::MAX));
    assert_eq!(set.len(), 9);
}

#[test]
fn fpset128_concurrent_insert_resize_and_zero_fp() {
    let set = Arc::new(FpSet128::with_shard_capacity(4));
    let threads = 8usize;
    let per_thread = 4_000usize;
    let overlap_space = 6_000usize;

    let mut handles = Vec::new();
    for tid in 0..threads {
        let s = Arc::clone(&set);
        handles.push(std::thread::spawn(move || {
            let mut newly_inserted = 0u64;
            if s.insert(0) {
                newly_inserted += 1;
            }
            for i in 0..per_thread {
                // Mix overlapping and thread-disjoint keys with non-zero high and low halves.
                let k = ((tid * 1_009 + i) % overlap_space) as u128;
                let fp = ((k.wrapping_mul(0x9e37_79b9_7f4a_7c15)) << 64)
                    | (k.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                if s.insert(fp) {
                    newly_inserted += 1;
                }
            }
            // Also force many entries into a single shard to trigger multi-generation resizes.
            for j in 0..300u128 {
                let single_shard_fp = (j + 1) | ((j + 1) << 64);
                if s.insert(single_shard_fp) {
                    newly_inserted += 1;
                }
            }
            newly_inserted
        }));
    }

    let mut total_winners = 0u64;
    for h in handles {
        total_winners += h.join().unwrap();
    }

    assert_eq!(set.len(), total_winners);
    assert!(set.contains(0));

    let mut expected = HashSet::new();
    expected.insert(0u128);
    for tid in 0..threads {
        for i in 0..per_thread {
            let k = ((tid * 1_009 + i) % overlap_space) as u128;
            let fp = ((k.wrapping_mul(0x9e37_79b9_7f4a_7c15)) << 64)
                | (k.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            expected.insert(fp);
        }
        for j in 0..300u128 {
            expected.insert((j + 1) | ((j + 1) << 64));
        }
    }
    assert_eq!(set.len(), expected.len() as u64);
    for fp in expected {
        assert!(set.contains(fp), "missing fp after concurrent resize");
    }
}

// ============================================================================
// 2. SymmetryGroup tests: subgroup closure, filtered subgroups, canonicalization
// ============================================================================

#[test]
fn symmetry_group_closure_split_and_filtered() {
    let intern = InternTable::from_seeded(&[], &["r1", "r2", "r3", "r4"]);
    let r1 = intern.lookup_atom("r1").unwrap();
    let r2 = intern.lookup_atom("r2").unwrap();
    let r3 = intern.lookup_atom("r3").unwrap();
    let r4 = intern.lookup_atom("r4").unwrap();

    // SymmetrySplit == Permutations({r1, r2}) \cup Permutations({r3, r4})
    // Swap(r1,r2) and Swap(r3,r4) generate Z2 x Z2 of order 4!
    let swap12 = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(r2)),
            (Value::Atom(r2), Value::Atom(r1)),
        ],
        sp(1),
    )
    .unwrap();
    let swap34 = Value::make_func(
        vec![
            (Value::Atom(r3), Value::Atom(r4)),
            (Value::Atom(r4), Value::Atom(r3)),
        ],
        sp(1),
    )
    .unwrap();
    let sym_set = Value::make_set(vec![swap12, swap34], sp(1)).unwrap();

    let group = SymmetryGroup::from_tla_set(&sym_set, 4, sp(1)).unwrap();
    assert_eq!(group.perms().len(), 4);

    let s_a = State(Box::from([Value::Atom(r2), Value::Atom(r4)]));
    let s_b = State(Box::from([Value::Atom(r1), Value::Atom(r3)]));
    let s_c = State(Box::from([Value::Atom(r2), Value::Atom(r3)]));
    let fp_a = group.canonical_fp128(&s_a).unwrap();
    let fp_b = group.canonical_fp128(&s_b).unwrap();
    let fp_c = group.canonical_fp128(&s_c).unwrap();
    assert_eq!(fp_a, fp_b);
    assert_eq!(fp_a, fp_c);

    // State with no symmetry equivalence between {r1, r2} and {r3, r4}.
    let s_cross = State(Box::from([Value::Atom(r3), Value::Atom(r1)]));
    assert_ne!(group.canonical_fp128(&s_cross).unwrap(), fp_a);

    // Reject non-bijective function.
    let bad_fn = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(r1)),
            (Value::Atom(r2), Value::Atom(r1)),
        ],
        sp(1),
    )
    .unwrap();
    let bad_set = Value::make_set(vec![bad_fn], sp(1)).unwrap();
    assert!(SymmetryGroup::from_tla_set(&bad_set, 4, sp(1)).is_err());
}

#[test]
fn canonical_fp128_aval_orbit_invariance() {
    use eistla_ir::{AVal, Bump, ShapeTable};

    let intern = InternTable::new();
    let r1 = intern.intern_atom("r1");
    let r2 = intern.intern_atom("r2");
    let r3 = intern.intern_atom("r3");
    let k1 = intern.intern_atom("k1");
    let k2 = intern.intern_atom("k2");

    // Generators: cycle(r1,r2,r3) + swap(r1,r2) + swap(k1,k2) -> S_3 x Z_2 (order 12).
    let gen_cycle = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(r2)),
            (Value::Atom(r2), Value::Atom(r3)),
            (Value::Atom(r3), Value::Atom(r1)),
        ],
        sp(1),
    )
    .unwrap();
    let gen_swap12 = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(r2)),
            (Value::Atom(r2), Value::Atom(r1)),
        ],
        sp(1),
    )
    .unwrap();
    let gen_swapk = Value::make_func(
        vec![
            (Value::Atom(k1), Value::Atom(k2)),
            (Value::Atom(k2), Value::Atom(k1)),
        ],
        sp(1),
    )
    .unwrap();
    let sym_set = Value::make_set(vec![gen_cycle, gen_swap12, gen_swapk], sp(1)).unwrap();
    let group = SymmetryGroup::from_tla_set(&sym_set, 5, sp(1)).unwrap();
    assert_eq!(group.perms().len(), 12);

    let bump = Bump::new();
    let shapes = ShapeTable::empty();
    let f_base = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(k1)),
            (Value::Atom(r2), Value::Atom(k2)),
            (Value::Atom(r3), Value::Atom(k1)),
        ],
        sp(1),
    )
    .unwrap();
    let s_base = [
        AVal::from_value(&f_base, &shapes, &bump).unwrap(),
        AVal::atom(r2),
        AVal::int(42),
    ];
    let base_fp = group.canonical_fp128_aval(&s_base, &shapes).unwrap();

    // Every group element applied to Value state must yield the exact same canonical_fp128_aval.
    for perm in group.perms() {
        let p_f = AVal::from_value(&f_base.permute(perm), &shapes, &bump).unwrap();
        let p_r = AVal::from_value(&Value::Atom(r2).permute(perm), &shapes, &bump).unwrap();
        let fp = group
            .canonical_fp128_aval(&[p_f, p_r, AVal::int(42)], &shapes)
            .unwrap();
        assert_eq!(fp, base_fp);
    }

    // Distinct orbit (all 3 mapped to k1 instead of {k1, k2}) gets a different fingerprint.
    let f_diff = Value::make_func(
        vec![
            (Value::Atom(r1), Value::Atom(k1)),
            (Value::Atom(r2), Value::Atom(k1)),
            (Value::Atom(r3), Value::Atom(k1)),
        ],
        sp(1),
    )
    .unwrap();
    let diff_fp = group
        .canonical_fp128_aval(
            &[
                AVal::from_value(&f_diff, &shapes, &bump).unwrap(),
                AVal::atom(r2),
                AVal::int(42),
            ],
            &shapes,
        )
        .unwrap();
    assert_ne!(diff_fp, base_fp);
}

#[test]
#[allow(clippy::too_many_lines)]
fn bfs_symmetry_deduplicates_without_permuting_stored_traces() {
    // Spec:
    //   CONSTANT Replicas
    //   Sym == Permutations(Replicas)
    //   VARIABLE leader
    //   Init == leader \in Replicas
    //   Next == leader' = leader
    //   NeverR2 == leader # r2
    let var_leader = VarId(0);
    let const_rep = ConstId(0);
    let op_rep = OpId(0);
    let op_sym = OpId(1);
    let op_init = OpId(2);
    let op_next = OpId(3);
    let op_inv = OpId(4);

    let rep_expr = HirExpr::Const {
        cid: const_rep,
        op: op_rep,
        span: sp(1),
    };
    let leader_expr = HirExpr::StateVar {
        var: var_leader,
        span: sp(2),
    };

    let spec = Arc::new(CompiledSpec {
        root_module: "SymTest".to_owned(),
        module_names: vec!["SymTest".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: var_leader,
            name: "leader".to_owned(),
            span: sp(2),
        }],
        constants: vec![ConstDecl {
            id: const_rep,
            op_id: op_rep,
            name: "Replicas".to_owned(),
            span: sp(1),
        }],
        declared_atoms: vec!["r1".to_owned(), "r2".to_owned(), "r3".to_owned()],
        ops: vec![
            OpDef {
                id: op_rep,
                name: "Replicas".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(const_rep),
                overridable: true,
            },
            OpDef {
                id: op_sym,
                name: "Sym".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(3),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Permutations,
                    args: vec![rep_expr.clone()],
                    span: sp(3),
                }),
                overridable: true,
            },
            OpDef {
                id: op_init,
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(4),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(leader_expr.clone()),
                    rhs: Box::new(rep_expr),
                    span: sp(4),
                }),
                overridable: true,
            },
            OpDef {
                id: op_next,
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(5),
                body: OpBody::Expr(HirExpr::Unchanged(Box::new(leader_expr.clone()), sp(5))),
                overridable: true,
            },
            OpDef {
                id: op_inv,
                name: "NotR1".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(6),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(leader_expr),
                    rhs: Box::new(HirExpr::Bool(false)),
                    span: sp(6),
                }),
                overridable: true,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(op_init),
        default_next: Some(op_next),
        default_spec: None,
    });

    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![ConstBinding::Assign {
            lhs: "Replicas".to_owned(),
            value: CfgValue::Set(vec![
                CfgValue::ModelValue("r1".to_owned()),
                CfgValue::ModelValue("r2".to_owned()),
                CfgValue::ModelValue("r3".to_owned()),
            ]),
            line: 1,
        }],
        symmetry: Some("Sym".to_owned()),
        ..CfgFile::default()
    };

    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let outcome = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    match outcome {
        CheckOutcome::Success(stats) => {
            assert_eq!(stats.distinct_states, 1);
            assert_eq!(stats.states_generated, 4);
        }
        other => panic!("expected success, got {other:?}"),
    }
}

// ============================================================================
// 3. Evaluator unit tests: floor_div, SubSeq, SelectSeq, EXCEPT @, LazySet,
//    MCTenure!Noted / Calm(l)' / Storage!prev'=want' / MCTenure!MCInit / ENABLED
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn floor_div_mod_and_subseq_semantics() {
    assert_eq!(floor_div(5, 2, sp(1)).unwrap(), 2);
    assert_eq!(floor_div(-1, 3, sp(1)).unwrap(), -1);
    assert_eq!(floor_div(7, -3, sp(1)).unwrap(), -3);
    assert_eq!(floor_div(-7, -3, sp(1)).unwrap(), 2);
    assert_eq!(floor_div(-6, 3, sp(1)).unwrap(), -2);
    assert_eq!(floor_div(6, -3, sp(1)).unwrap(), -2);
    assert!(matches!(
        floor_div(1, 0, sp(1)).unwrap_err().kind,
        EvalErrorKind::DivisionByZero
    ));

    assert_eq!(tla_mod(-1, 3, sp(1)).unwrap(), 2);
    assert_eq!(tla_mod(7, 3, sp(1)).unwrap(), 1);
    assert!(tla_mod(7, -3, sp(1)).is_err());

    let spec = Arc::new(CompiledSpec {
        root_module: "SeqOps".to_owned(),
        module_names: vec!["SeqOps".to_owned()],
        strings: vec!["five".to_owned()],
        vars: Vec::new(),
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "IsEven".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: LocalId(0),
                    name: "x".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Mod,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp(1),
                        }),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(1),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "UnusedFailingConst".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Expr(HirExpr::Choose {
                    binder: Binder {
                        pattern: BinderPattern::Single(LocalId(1)),
                        set: Box::new(HirExpr::SetEnum(Vec::new(), sp(2))),
                        span: sp(2),
                    },
                    body: Box::new(HirExpr::Bool(true)),
                    span: sp(2),
                }),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);

    let seq_expr = HirExpr::Tuple(
        vec![HirExpr::Int(10), HirExpr::Int(15), HirExpr::Int(20)],
        sp(3),
    );

    // SubSeq(s, m, n): m > n returns <<>>, even if m > len or n < 1.
    let sub_empty = HirExpr::Builtin {
        op: BuiltinOp::SubSeq,
        args: vec![seq_expr.clone(), HirExpr::Int(5), HirExpr::Int(2)],
        span: sp(3),
    };
    assert_eq!(
        eval.eval_hir(&ctx, &sub_empty, &[], None, false).unwrap(),
        Value::empty_seq()
    );

    let sub_slice = HirExpr::Builtin {
        op: BuiltinOp::SubSeq,
        args: vec![seq_expr.clone(), HirExpr::Int(2), HirExpr::Int(3)],
        span: sp(3),
    };
    assert_eq!(
        eval.eval_hir(&ctx, &sub_slice, &[], None, false).unwrap(),
        Value::Seq(Arc::from([Value::Int(15), Value::Int(20)]))
    );

    // SubSeq out of bounds when m <= n errors cleanly.
    let sub_oob = HirExpr::Builtin {
        op: BuiltinOp::SubSeq,
        args: vec![seq_expr.clone(), HirExpr::Int(0), HirExpr::Int(2)],
        span: sp(3),
    };
    assert!(matches!(
        eval.eval_hir(&ctx, &sub_oob, &[], None, false)
            .unwrap_err()
            .kind,
        EvalErrorKind::IndexOutOfBounds { index: 0, len: 3 }
    ));

    // SelectSeq with OpRef AND with Lambda capturing outer local.
    let sel_opref = HirExpr::Builtin {
        op: BuiltinOp::SelectSeq,
        args: vec![
            seq_expr.clone(),
            HirExpr::OpRef {
                op: OpId(0),
                span: sp(4),
            },
        ],
        span: sp(4),
    };
    assert_eq!(
        eval.eval_hir(&ctx, &sel_opref, &[], None, false).unwrap(),
        Value::Seq(Arc::from([Value::Int(10), Value::Int(20)]))
    );

    let sel_lambda = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(10),
            name: "thresh".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(12),
            span: sp(5),
        }],
        body: Box::new(HirExpr::Builtin {
            op: BuiltinOp::SelectSeq,
            args: vec![
                seq_expr,
                HirExpr::Lambda {
                    params: vec![LocalId(11)],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(11),
                            span: sp(5),
                        }),
                        rhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(10),
                            span: sp(5),
                        }),
                        span: sp(5),
                    }),
                    span: sp(5),
                },
            ],
            span: sp(5),
        }),
        span: sp(5),
    };
    assert_eq!(
        eval.eval_hir(&ctx, &sel_lambda, &[], None, false).unwrap(),
        Value::Seq(Arc::from([Value::Int(15), Value::Int(20)]))
    );

    // "five" \in Nat raises TypeError cleanly.
    let bad_nat = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(HirExpr::Str(StrId(0))),
        rhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
        span: sp(6),
    };
    assert!(matches!(
        eval.eval_hir(&ctx, &bad_nat, &[], None, false)
            .unwrap_err()
            .kind,
        EvalErrorKind::TypeError { .. }
    ));

    // Calling the unused failing constant op surfaces its error when invoked.
    assert!(eval.eval_op(&ctx, OpId(1), &[], None, false, &[]).is_err());
}

#[test]
#[allow(clippy::too_many_lines)]
fn evaluator_primed_ops_noted_calm_prev_and_mcinit() {
    // Models:
    //   VARIABLES x, y, calm
    //   Calm == x > 0
    //   Init == x \in {0, 1} /\ x = 1 /\ y = x + 10 /\ calm = FALSE
    //   Step == x' = x + 1 /\ y' = x' + 10
    //   Noted == calm' = (Calm /\ Calm')
    //   Next == Step /\ Noted
    //   PartialAction == x' = 99   (leaves y and calm unassigned -> ENABLED must return TRUE!)
    let var_x = VarId(0);
    let var_y = VarId(1);
    let var_calm = VarId(2);
    let op_calm = OpId(0);
    let op_init = OpId(1);
    let op_step = OpId(2);
    let op_noted = OpId(3);
    let op_next = OpId(4);

    let x = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let y = HirExpr::StateVar {
        var: var_y,
        span: sp(1),
    };
    let calm = HirExpr::StateVar {
        var: var_calm,
        span: sp(1),
    };
    let xp = HirExpr::Prime(Box::new(x.clone()), sp(2));
    let yp = HirExpr::Prime(Box::new(y), sp(2));
    let calmp = HirExpr::Prime(Box::new(calm), sp(2));

    let spec = Arc::new(CompiledSpec {
        root_module: "PrimedTest".to_owned(),
        module_names: vec!["PrimedTest".to_owned()],
        strings: vec!["count".to_owned()],
        vars: vec![
            VarDecl {
                id: var_x,
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: var_y,
                name: "y".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: var_calm,
                name: "calm".to_owned(),
                span: sp(1),
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: op_calm,
                name: "Calm".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(x.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                overridable: false,
            },
            OpDef {
                id: op_init,
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(3),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(x.clone()),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Range,
                                lhs: Box::new(HirExpr::Int(0)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(3),
                            }),
                            span: sp(3),
                        },
                        // Consistency check on already-bound cur_init[x] + reading cur_init[x] in y = x + 10.
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(x.clone()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::StateVar {
                                var: var_y,
                                span: sp(3),
                            }),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(x.clone()),
                                rhs: Box::new(HirExpr::Int(10)),
                                span: sp(3),
                            }),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::StateVar {
                                var: var_calm,
                                span: sp(3),
                            }),
                            rhs: Box::new(HirExpr::Bool(false)),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                )),
                overridable: false,
            },
            OpDef {
                id: op_step,
                name: "Step".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(4),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(xp.clone()),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(x),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(4),
                            }),
                            span: sp(4),
                        },
                        // Storage!prev' = want' pattern: reads already-bound s_next[x]!
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(yp),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(xp.clone()),
                                rhs: Box::new(HirExpr::Int(10)),
                                span: sp(4),
                            }),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                )),
                overridable: false,
            },
            OpDef {
                id: op_noted,
                name: "Noted".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(5),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(calmp),
                    rhs: Box::new(HirExpr::And(
                        vec![
                            HirExpr::OpCall {
                                op: op_calm,
                                args: Vec::new(),
                                span: sp(5),
                            },
                            HirExpr::Prime(
                                Box::new(HirExpr::OpCall {
                                    op: op_calm,
                                    args: Vec::new(),
                                    span: sp(5),
                                }),
                                sp(5),
                            ),
                        ],
                        sp(5),
                    )),
                    span: sp(5),
                }),
                overridable: false,
            },
            OpDef {
                id: op_next,
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(6),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_step,
                            args: Vec::new(),
                            span: sp(6),
                        },
                        HirExpr::OpCall {
                            op: op_noted,
                            args: Vec::new(),
                            span: sp(6),
                        },
                    ],
                    sp(6),
                )),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(op_init),
        default_next: Some(op_next),
        default_spec: None,
    });

    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);

    let inits = eval.generate_init(&ctx, op_init).unwrap();
    assert_eq!(inits.len(), 1);
    assert_eq!(
        inits[0],
        State(Box::from([
            Value::Int(1),
            Value::Int(11),
            Value::Bool(false)
        ]))
    );

    let nexts = eval.generate_next(&ctx, op_next, &inits[0]).unwrap();
    assert_eq!(nexts.len(), 1);
    assert_eq!(
        nexts[0].state,
        State(Box::from([
            Value::Int(2),
            Value::Int(12),
            Value::Bool(true)
        ]))
    );

    // Partial action x' = 99 leaves y' and calm' unconstrained -> ENABLED is TRUE!
    let partial = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(xp),
        rhs: Box::new(HirExpr::Int(99)),
        span: sp(7),
    };
    assert!(eval.check_enabled(&ctx, &partial, &inits[0]).unwrap());

    // EXCEPT with @ on nested record.
    let rec_ctor = HirExpr::RecordCtor(vec![(StrId(0), HirExpr::Int(5))], sp(8));
    let except_expr = HirExpr::Except {
        base: Box::new(rec_ctor),
        updates: vec![ExceptUpdate {
            path: vec![ExceptStep::Field(StrId(0))],
            at_local: LocalId(0),
            value: HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(8),
                }),
                rhs: Box::new(HirExpr::Int(3)),
                span: sp(8),
            },
            span: sp(8),
        }],
        span: sp(8),
    };
    assert_eq!(
        eval.eval_hir(&ctx, &except_expr, &[], None, false)
            .unwrap()
            .field(StrId(0), sp(8))
            .unwrap(),
        Value::Int(8)
    );
}

// ============================================================================
// 4. Counter end-to-end tests: BFS (1 & 4 workers), Liveness, Simulate, CLI
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn counter_bfs_exhaustive_and_all_violation_exit_codes() {
    let f = CounterFixture::new();

    // 1. FairSpec success (1 and 4 workers must both find 6 distinct states).
    for workers in [1, 4] {
        let mut cfg = counter_cfg("FairSpec", CfgValue::Int(5));
        cfg.invariants = vec!["TypeOK".to_owned(), "NonNegative".to_owned()];
        cfg.properties = vec![
            "StepsByOneOrWraps".to_owned(),
            "EventuallyMax".to_owned(),
            "AlwaysEventuallyZero".to_owned(),
        ];
        let mut rcfg = default_run_cfg(RunMode::Check);
        rcfg.workers = workers;
        let (outcome, code, out) = f.run(cfg, &rcfg);
        assert_eq!(code, 0, "{out}");
        assert!(matches!(
            outcome,
            CheckOutcome::Success(CheckStats {
                distinct_states: 6,
                ..
            })
        ));
        assert!(out.contains("Model checking completed. No error has been found."));
        assert!(out.contains("distinct states found, 0 states left on queue."));
    }

    // 2. Override Max <- Limit (Limit = 4 => 5 distinct states!).
    let mut split_cfg = CfgFile {
        specification: Some("FairSpec".to_owned()),
        constants: vec![ConstBinding::Substitute {
            lhs: "Max".to_owned(),
            rhs: "Limit".to_owned(),
            line: 1,
        }],
        invariants: vec!["TypeOK".to_owned()],
        ..CfgFile::default()
    };
    let (outcome, code, _) = f.run(split_cfg.clone(), &default_run_cfg(RunMode::Check));
    assert_eq!(code, 0);
    assert!(matches!(
        outcome,
        CheckOutcome::Success(CheckStats {
            distinct_states: 5,
            ..
        })
    ));

    // 3. Invariant violation (normal + -tool mode).
    split_cfg.invariants.push("BelowThree".to_owned());
    let mut tool_rcfg = default_run_cfg(RunMode::Check);
    tool_rcfg.tool_mode = true;
    let (_, code, out) = f.run(split_cfg, &tool_rcfg);
    assert_eq!(code, 12);
    assert!(out.contains("@!@!@STARTMSG"));
    assert!(out.contains("\nInvariant BelowThree is violated.\n"));
    assert!(!out.contains("Error: Invariant"));

    // 4. Initial state invariant violation.
    let mut init_inv = counter_cfg("Spec", CfgValue::Int(5));
    init_inv.invariants = vec!["StartsAtOne".to_owned()];
    let (_, code, out) = f.run(init_inv, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 12);
    assert!(out.contains("Invariant StartsAtOne is violated by the initial state:"));

    // 5. Box property []P reported as invariant (exit 12).
    let mut box_cfg = counter_cfg("Spec", CfgValue::Int(5));
    box_cfg.properties = vec!["AlwaysBelowThree".to_owned()];
    let (_, code, out) = f.run(box_cfg, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 12);
    assert!(out.contains("Invariant AlwaysBelowThree is violated."));

    // 6. Action property violation (exit 13).
    let mut act_cfg = counter_cfg("Spec", CfgValue::Int(5));
    act_cfg.properties = vec!["NeverDecreases".to_owned()];
    let (_, code, out) = f.run(act_cfg, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 13);
    assert!(out.contains("Action property NeverDecreases is violated."));

    // 7. Refinement property violation (Init /\ [][n' >= n]_n -> exit 13 with location).
    let mut ref_cfg = counter_cfg("Spec", CfgValue::Int(5));
    ref_cfg.properties = vec!["MonotoneSpec".to_owned()];
    let (_, code, out) = f.run(ref_cfg, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 13);
    assert!(out.contains("Action property line "));

    // 8. Liveness violation under Spec (no WF_ -> stuttering counterexample, exit 13).
    let mut live_cfg = counter_cfg("Spec", CfgValue::Int(5));
    live_cfg.properties = vec!["EventuallyMax".to_owned()];
    let (_, code, out) = f.run(live_cfg, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 13);
    assert!(out.contains("Temporal properties were violated."));

    // 9. Deadlock (StopSpec with check_deadlock = true -> exit 11, false -> exit 0).
    let dead_cfg = counter_cfg("StopSpec", CfgValue::Int(5));
    let mut deadlock_run = default_run_cfg(RunMode::Check);
    deadlock_run.check_deadlock = true;
    let (_, code, out) = f.run(dead_cfg.clone(), &deadlock_run);
    assert_eq!(code, 11);
    assert!(out.contains("Deadlock reached."));
    let (_, code_ok, _) = f.run(dead_cfg, &default_run_cfg(RunMode::Check));
    assert_eq!(code_ok, 0);

    // 10. False assumption (Max = 0 -> exit 10, "Assumption ... is false.").
    let false_assume = counter_cfg("Spec", CfgValue::Int(0));
    let (_, code, out) = f.run(false_assume, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 10);
    assert!(out.contains("is false."));

    // 11. Assumption evaluation error (Max = "five" -> exit 10, NOT "is false.").
    let eval_err_assume = counter_cfg("Spec", CfgValue::Str("five".to_owned()));
    let (_, code, out) = f.run(eval_err_assume, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 10);
    assert!(out.contains("Evaluating assumption"));
    assert!(!out.contains("is false."));

    // 12. Assert in action (exit 14) and Assert in invariant (exit 76).
    let assert_act = counter_cfg("AssertSpec", CfgValue::Int(5));
    let (_, code, out) = f.run(assert_act, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 14);
    assert!(out.contains("The first argument of Assert evaluated to FALSE"));

    let mut assert_inv = counter_cfg("Spec", CfgValue::Int(5));
    assert_inv.invariants = vec!["AssertBelowThree".to_owned()];
    let (_, code, out) = f.run(assert_inv, &default_run_cfg(RunMode::Check));
    assert_eq!(code, 76);
    assert!(out.contains("The first argument of Assert evaluated to FALSE"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn liveness_sf_vs_wf_intermittent_enabledness() {
    // 3-state system: s=0 <-> s=1 (via Toggle), s=0 -> s=2 (via Finish).
    // Finish is ONLY enabled when s=0 (intermittently enabled on cycle 0<->1!).
    // Toggle has WF_s(Toggle) so infinite stuttering at 0 or 1 is excluded.
    // Under WF_s(Toggle) /\ WF_s(Finish): cycle 0<->1 is FAIR, so <>(s = 2) and (s = 0 ~> s = 2) are VIOLATED!
    // Under WF_s(Toggle) /\ SF_s(Finish): cycle 0<->1 is UNFAIR (Finish enabled infinitely often at 0),
    // and at s=2 both Toggle and Finish are disabled, so <>(s = 2) and (s = 0 ~> s = 2) HOLD!
    let var_s = VarId(0);
    let s = HirExpr::StateVar {
        var: var_s,
        span: sp(1),
    };
    let sp_s = HirExpr::Prime(Box::new(s.clone()), sp(1));
    let toggle_act = HirExpr::Or(
        vec![
            HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(s.clone()),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(1),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(sp_s.clone()),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(1),
                    },
                ],
                sp(1),
            ),
            HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(s.clone()),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(1),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(sp_s.clone()),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(1),
                    },
                ],
                sp(1),
            ),
        ],
        sp(1),
    );
    let finish_act = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(s.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(sp_s),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let prop_ev_2 = OpId(0);
    let prop_leads_to = OpId(1);
    let spec = Arc::new(CompiledSpec {
        root_module: "SFTest".to_owned(),
        module_names: vec!["SFTest".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: var_s,
            name: "s".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: prop_ev_2,
                name: "EvTwo".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span: sp(3),
                body: OpBody::Expr(HirExpr::Eventually(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(s.clone()),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(3),
                    }),
                    sp(3),
                )),
                overridable: false,
            },
            OpDef {
                id: prop_leads_to,
                name: "ZeroLeadsToTwo".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span: sp(4),
                body: OpBody::Expr(HirExpr::LeadsTo(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(s.clone()),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(4),
                    }),
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(s.clone()),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(4),
                    }),
                    sp(4),
                )),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let graph = StateGraph {
        states: vec![
            State(Box::from([Value::Int(0)])),
            State(Box::from([Value::Int(1)])),
            State(Box::from([Value::Int(2)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1, 2], vec![0], vec![]],
        edge_targets: std::collections::HashMap::new(),
    };

    let props = vec![
        ("EvTwo".to_owned(), prop_ev_2),
        ("ZeroLeadsToTwo".to_owned(), prop_leads_to),
    ];

    let wf_res = check_liveness(
        &eval,
        &ctx,
        &graph,
        &[
            (false, s.clone(), toggle_act.clone()),
            (false, s.clone(), finish_act.clone()),
        ],
        &props,
    )
    .unwrap();
    assert!(wf_res.is_some(), "WF must allow 0<->1 cycle");

    let sf_res = check_liveness(
        &eval,
        &ctx,
        &graph,
        &[(false, s.clone(), toggle_act), (true, s, finish_act)],
        &props,
    )
    .unwrap();
    assert!(sf_res.is_none(), "SF must rule out 0<->1 cycle");
}

#[test]
fn simulation_determinism_and_liveness() {
    let f = CounterFixture::new();

    // FairSpec passes simulation deterministically across fixed seed.
    let mut ok_cfg = counter_cfg("FairSpec", CfgValue::Int(5));
    ok_cfg.invariants = vec!["TypeOK".to_owned()];
    ok_cfg.properties = vec!["StepsByOneOrWraps".to_owned(), "EventuallyMax".to_owned()];

    let sim_cfg = RunConfig {
        mode: RunMode::Simulate {
            traces: 20,
            depth: 20,
        },
        workers: 2,
        seed: 42,
        ..default_run_cfg(RunMode::Check)
    };
    let (mut out1, code1, text1) = f.run(ok_cfg.clone(), &sim_cfg);
    let (mut out2, code2, text2) = f.run(ok_cfg.clone(), &sim_cfg);
    assert_eq!(code1, 0, "{text1}");
    assert_eq!(code2, 0, "{text2}");
    if let CheckOutcome::Success(s1) = &mut out1 {
        s1.duration_ms = 0;
    }
    if let CheckOutcome::Success(s2) = &mut out2 {
        s2.duration_ms = 0;
    }
    assert_eq!(out1, out2);
    assert!(text1.contains("Progress: "));
    assert!(text1.contains(" states checked."));

    // Direct `run_simulate` smoke check.
    let ctx = RuntimeContext::new(Arc::clone(&f.spec), ok_cfg, [], 42).unwrap();
    let eval = HirEvaluator::new(Arc::clone(&f.spec));
    let direct = run_simulate(&eval, &ctx, &sim_cfg);
    assert!(matches!(direct, CheckOutcome::Success(_)));

    // Spec without WF violates liveness in simulation.
    let mut live_cfg = counter_cfg("Spec", CfgValue::Int(5));
    live_cfg.properties = vec!["EventuallyMax".to_owned()];
    let (_, code, out) = f.run(
        live_cfg,
        &RunConfig {
            mode: RunMode::Simulate {
                traces: 5,
                depth: 15,
            },
            workers: 1,
            seed: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert_eq!(code, 13, "{out}");
    assert!(out.contains("Temporal properties were violated."));
}

#[test]
fn cli_flag_parsing_and_cluster_hook() {
    fn dummy_hook(_: &dyn SpecEvaluator, _: &dyn EvalContext, _: &RunConfig) -> CheckOutcome {
        CheckOutcome::Success(CheckStats {
            states_generated: 99,
            distinct_states: 42,
            queue_left: 0,
            max_depth: 3,
            states_checked: 42,
            duration_ms: 1,
        })
    }

    let args: Vec<String> = [
        "-config",
        "models/Counter.cfg",
        "-workers",
        "4",
        "-deadlock",
        "-simulate",
        "num=50",
        "-depth",
        "20",
        "-seed",
        "42",
        "-fp",
        "0",
        "-lncheck",
        "final",
        "-tool",
        "-cleanup",
        "-metadir",
        "/tmp/meta",
        "--cluster-nodes",
        "127.0.0.1:9001,127.0.0.1:9002",
        "--node-id",
        "1",
        "Counter.tla",
    ]
    .into_iter()
    .map(ToOwned::to_owned)
    .collect();

    let parsed = parse_cli_args(&args).unwrap();
    assert_eq!(parsed.module, "Counter");
    assert_eq!(parsed.workers, 4);
    assert!(!parsed.check_deadlock);
    assert!(parsed.tool_mode);
    assert_eq!(
        parsed.mode,
        RunMode::Simulate {
            traces: 50,
            depth: 20
        }
    );
    let rcfg = parsed.into_run_config();
    assert_eq!(rcfg.cluster.as_ref().unwrap().node_id, 1);
    assert_eq!(rcfg.cluster.as_ref().unwrap().nodes.len(), 2);

    // ClusterHook invocation test.
    let f = CounterFixture::new();
    let cfg = counter_cfg("Spec", CfgValue::Int(5));
    let eval = HirEvaluator::new(Arc::clone(&f.spec));
    let ctx = RuntimeContext::new(Arc::clone(&f.spec), cfg, [], 1).unwrap();
    let outcome = run_checker(&eval, &ctx, &rcfg, Some(dummy_hook));
    assert!(matches!(
        outcome,
        CheckOutcome::Success(CheckStats {
            distinct_states: 42,
            ..
        })
    ));

    // Also verify extern TraceData binding via `with_extern_names`.
    let mut ext_spec = (*f.spec).clone();
    ext_spec.extern_modules.push(ExternModuleDecl {
        module_name: "TraceData".to_owned(),
        symbols: vec![(ExternId(0), OpId(0), "TraceSource".to_owned())],
    });
    ext_spec.ops[0].body = OpBody::Extern(ExternId(0));
    let mut map = HashMap::new();
    map.insert("TraceSource".to_owned(), Value::Int(7));
    let ext_ctx =
        RuntimeContext::with_extern_names(Arc::new(ext_spec), CfgFile::default(), &map, 1).unwrap();
    assert_eq!(ext_ctx.extern_value(ExternId(0)), Some(&Value::Int(7)));

    // Verify unused `TraceState` import type checks cleanly.
    let _ = TraceState {
        action_label: "Init".to_owned(),
        state: State(Box::from([])),
    };
    let _ = UnaryOp::Neg;
}

#[test]
#[allow(clippy::too_many_lines)]
fn builtins_quantifiers_sets_and_functions_eval() {
    let spec = Arc::new(CompiledSpec {
        root_module: "BuiltinsTest".to_owned(),
        module_names: vec!["BuiltinsTest".to_owned()],
        strings: vec!["x".to_owned()],
        vars: Vec::new(),
        constants: Vec::new(),
        declared_atoms: vec!["a1".to_owned(), "a2".to_owned(), "a3".to_owned()],
        ops: Vec::new(),
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx1 = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 77).unwrap();
    let ctx2 = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 77).unwrap();
    let eval = HirEvaluator::new(spec);

    // SortSeq(<<3, 1, 2>>, LAMBDA x, y: x > y) == <<3, 2, 1>> (reversed comparison)
    let sort_expr = HirExpr::Builtin {
        op: BuiltinOp::SortSeq,
        args: vec![
            HirExpr::Tuple(
                vec![HirExpr::Int(3), HirExpr::Int(1), HirExpr::Int(2)],
                sp(1),
            ),
            HirExpr::Lambda {
                params: vec![LocalId(0), LocalId(1)],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp(1),
                    }),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(1),
                        span: sp(1),
                    }),
                    span: sp(1),
                }),
                span: sp(1),
            },
        ],
        span: sp(1),
    };
    assert_eq!(
        eval.eval_hir(&ctx1, &sort_expr, &[], None, false).unwrap(),
        Value::Seq(Arc::from([Value::Int(3), Value::Int(2), Value::Int(1)]))
    );

    // Permutations({1, 2, 3}) has cardinality 6.
    let perms_expr = HirExpr::Builtin {
        op: BuiltinOp::Cardinality,
        args: vec![HirExpr::Builtin {
            op: BuiltinOp::Permutations,
            args: vec![HirExpr::SetEnum(
                vec![HirExpr::Int(1), HirExpr::Int(2), HirExpr::Int(3)],
                sp(2),
            )],
            span: sp(2),
        }],
        span: sp(2),
    };
    assert_eq!(
        eval.eval_hir(&ctx1, &perms_expr, &[], None, false).unwrap(),
        Value::Int(6)
    );

    // RandomElement is deterministic across same-seed RuntimeContexts.
    let rand_expr = HirExpr::Builtin {
        op: BuiltinOp::RandomElement,
        args: vec![HirExpr::BinOp {
            op: BinOp::Range,
            lhs: Box::new(HirExpr::Int(10)),
            rhs: Box::new(HirExpr::Int(20)),
            span: sp(3),
        }],
        span: sp(3),
    };
    let r1 = eval.eval_hir(&ctx1, &rand_expr, &[], None, false).unwrap();
    let r2 = eval.eval_hir(&ctx2, &rand_expr, &[], None, false).unwrap();
    assert_eq!(r1, r2);
    assert!(matches!(r1, Value::Int(v) if (10..=20).contains(&v)));

    // CHOOSE returns smallest canonical match, and fails cleanly when empty.
    let choose_ok = HirExpr::Choose {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5)),
                span: sp(4),
            }),
            span: sp(4),
        },
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp(4),
            }),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp(4),
        }),
        span: sp(4),
    };
    assert_eq!(
        eval.eval_hir(&ctx1, &choose_ok, &[], None, false).unwrap(),
        Value::Int(3)
    );
    let choose_empty = HirExpr::Choose {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(4))),
            span: sp(4),
        },
        body: Box::new(HirExpr::Bool(false)),
        span: sp(4),
    };
    assert!(matches!(
        eval.eval_hir(&ctx1, &choose_empty, &[], None, false)
            .unwrap_err()
            .kind,
        EvalErrorKind::EvalFailure { .. }
    ));

    // BIGUNION {{1, 2}, {2, 3}} == {1, 2, 3} and SUBSET {1, 2} has cardinality 4.
    let bigunion_expr = HirExpr::BigUnion(
        Box::new(HirExpr::SetEnum(
            vec![
                HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(5)),
                HirExpr::SetEnum(vec![HirExpr::Int(2), HirExpr::Int(3)], sp(5)),
            ],
            sp(5),
        )),
        sp(5),
    );
    assert_eq!(
        eval.eval_hir(&ctx1, &bigunion_expr, &[], None, false)
            .unwrap()
            .enumerate_at(sp(5))
            .unwrap(),
        vec![Value::Int(1), Value::Int(2), Value::Int(3)]
    );
    let subset_card = HirExpr::Builtin {
        op: BuiltinOp::Cardinality,
        args: vec![HirExpr::Subset(
            Box::new(HirExpr::SetEnum(
                vec![HirExpr::Int(1), HirExpr::Int(2)],
                sp(6),
            )),
            sp(6),
        )],
        span: sp(6),
    };
    assert_eq!(
        eval.eval_hir(&ctx1, &subset_card, &[], None, false)
            .unwrap(),
        Value::Int(4)
    );

    // Multi-binder FuncCtor [a \in {1, 2}, b \in {10, 20} |-> a + b] evaluated at (2, 20) == 22.
    let multi_fn = HirExpr::FuncCtor {
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(1), HirExpr::Int(2)],
                    sp(7),
                )),
                span: sp(7),
            },
            Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(10), HirExpr::Int(20)],
                    sp(7),
                )),
                span: sp(7),
            },
        ],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp(7),
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp(7),
            }),
            span: sp(7),
        }),
        span: sp(7),
    };
    let app = HirExpr::FuncApp {
        func: Box::new(multi_fn),
        args: vec![HirExpr::Int(2), HirExpr::Int(20)],
        span: sp(7),
    };
    assert_eq!(
        eval.eval_hir(&ctx1, &app, &[], None, false).unwrap(),
        Value::Int(22)
    );
}

#[test]
fn runtime_context_binds_constant_from_extern_substitution() {
    let spec = Arc::new(CompiledSpec {
        root_module: "M".to_owned(),
        module_names: vec!["M".to_owned()],
        vars: vec![],
        constants: vec![eistla_ir::ConstDecl {
            id: ConstId(0),
            op_id: OpId(0),
            name: "Replicas".to_owned(),
            span: sp(1),
        }],
        strings: vec!["existing".to_owned()],
        declared_atoms: vec![],
        ops: vec![eistla_ir::OpDef {
            id: OpId(0),
            name: "Replicas".to_owned(),
            module: eistla_ir::ModuleId(0),
            params: vec![],
            level: OpLevel::Constant,
            body: OpBody::Constant(ConstId(0)),
            is_recursive: false,
            overridable: true,
            span: sp(1),
        }],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    let intern = InternTable::from_seeded(&["existing"], &[]);
    let extra_str = intern.intern_str("r1");
    let mut extern_by_name = std::collections::HashMap::new();
    extern_by_name.insert("TraceReplicas".to_owned(), Value::Str(extra_str));

    let cfg = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "Replicas".to_owned(),
            rhs: "TraceReplicas".to_owned(),
            line: 1,
        }],
        ..CfgFile::default()
    };

    let ctx = RuntimeContext::with_extern_and_intern(
        Arc::clone(&spec),
        cfg.clone(),
        intern,
        &extern_by_name,
        1,
    )
    .expect("extern constant substitution should succeed");
    assert_eq!(
        ctx.const_value(ConstId(0)),
        Some(&Value::Str(extra_str)),
        "constant should resolve to bound extern value"
    );
    assert_eq!(ctx.intern().get_str(extra_str), "r1");

    // Without the extern symbol in map, substitution must fail with ConfigError.
    let Err(err) = RuntimeContext::with_extern_and_intern(
        spec,
        cfg,
        InternTable::new(),
        &std::collections::HashMap::new(),
        1,
    ) else {
        panic!("missing extern rhs must return ConfigError");
    };
    assert!(matches!(
        err.kind,
        eistla_ir::EvalErrorKind::ConfigError { .. }
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn cps_action_call_restores_caller_local_frame_in_continuation() {
    let spec = Arc::new(CompiledSpec {
        root_module: "CpsFrame".to_owned(),
        module_names: vec!["CpsFrame".to_owned()],
        vars: vec![
            eistla_ir::VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            eistla_ir::VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![],
        strings: vec!["k".to_owned(), "v".to_owned()],
        declared_atoms: vec![],
        ops: vec![
            eistla_ir::OpDef {
                id: OpId(0),
                name: "Helper".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![eistla_ir::OpParam {
                    local: LocalId(0),
                    name: "r".to_owned(),
                    arity: 0,
                }],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(1),
                            span: sp(2),
                        }),
                        sp(2),
                    )),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp(2),
                    }),
                    span: sp(2),
                }),
                is_recursive: false,
                overridable: true,
                span: sp(2),
            },
            eistla_ir::OpDef {
                id: OpId(1),
                name: "Step".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: LocalId(0),
                        name: "e".to_owned(),
                        params: vec![],
                        body: HirExpr::RecordCtor(
                            vec![(StrId(0), HirExpr::Int(1)), (StrId(1), HirExpr::Int(42))],
                            sp(3),
                        ),
                        span: sp(3),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::OpCall {
                                op: OpId(0),
                                args: vec![HirExpr::FieldAccess {
                                    record: Box::new(HirExpr::LocalVar {
                                        local: LocalId(0),
                                        span: sp(4),
                                    }),
                                    field: StrId(0),
                                    span: sp(4),
                                }],
                                span: sp(4),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(
                                    Box::new(HirExpr::StateVar {
                                        var: VarId(0),
                                        span: sp(4),
                                    }),
                                    sp(4),
                                )),
                                rhs: Box::new(HirExpr::FieldAccess {
                                    record: Box::new(HirExpr::LocalVar {
                                        local: LocalId(0),
                                        span: sp(4),
                                    }),
                                    field: StrId(1),
                                    span: sp(4),
                                }),
                                span: sp(4),
                            },
                        ],
                        sp(4),
                    )),
                    span: sp(3),
                }),
                is_recursive: false,
                overridable: true,
                span: sp(3),
            },
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: Some(OpId(1)),
        default_spec: None,
    });

    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, CfgFile::default(), [], 1).expect("init ctx");
    let state = State(Box::from([Value::Int(0), Value::Int(0)]));
    let trs = eval
        .generate_next(&ctx, OpId(1), &state)
        .expect("Step continuation must see caller LocalId(0) record");
    assert_eq!(trs.len(), 1);
    assert_eq!(trs[0].state.0[0], Value::Int(42));
    assert_eq!(trs[0].state.0[1], Value::Int(1));
}

#[test]
#[allow(clippy::too_many_lines)]
fn lazy_let_skips_unguarded_errors_and_avoids_stale_primed_cache() {
    let spec = Arc::new(CompiledSpec {
        root_module: "LazyLet".to_owned(),
        module_names: vec!["LazyLet".to_owned()],
        vars: vec![
            eistla_ir::VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            eistla_ir::VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![],
        strings: vec![],
        declared_atoms: vec![],
        ops: vec![
            // LET bad == CHOOSE v \in {} : TRUE IN FALSE /\ bad = 0
            eistla_ir::OpDef {
                id: OpId(0),
                name: "PureShortCircuit".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![],
                level: OpLevel::Constant,
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: LocalId(0),
                        name: "bad".to_owned(),
                        params: vec![],
                        body: HirExpr::Choose {
                            binder: Binder {
                                pattern: BinderPattern::Single(LocalId(1)),
                                set: Box::new(HirExpr::SetEnum(vec![], sp(2))),
                                span: sp(2),
                            },
                            body: Box::new(HirExpr::Bool(true)),
                            span: sp(2),
                        },
                        span: sp(2),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::Bool(false),
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::LocalVar {
                                    local: LocalId(0),
                                    span: sp(2),
                                }),
                                rhs: Box::new(HirExpr::Int(0)),
                                span: sp(2),
                            },
                        ],
                        sp(2),
                    )),
                    span: sp(2),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            // Action guard skips out-of-bounds LET: LET bad == <<1>>[-1] IN x > 0 /\ x' = bad
            eistla_ir::OpDef {
                id: OpId(1),
                name: "GuardedAct".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: LocalId(0),
                        name: "bad".to_owned(),
                        params: vec![],
                        body: HirExpr::FuncApp {
                            func: Box::new(HirExpr::Tuple(vec![HirExpr::Int(1)], sp(3))),
                            args: vec![HirExpr::Int(-1)],
                            span: sp(3),
                        },
                        span: sp(3),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Gt,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: VarId(0),
                                    span: sp(3),
                                }),
                                rhs: Box::new(HirExpr::Int(0)),
                                span: sp(3),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(
                                    Box::new(HirExpr::StateVar {
                                        var: VarId(0),
                                        span: sp(3),
                                    }),
                                    sp(3),
                                )),
                                rhs: Box::new(HirExpr::LocalVar {
                                    local: LocalId(0),
                                    span: sp(3),
                                }),
                                span: sp(3),
                            },
                        ],
                        sp(3),
                    )),
                    span: sp(3),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            // Backtracking over primed LET:
            // LET n == x' + 1 IN \E v \in {1, 2} : x' = v /\ y' = n
            eistla_ir::OpDef {
                id: OpId(2),
                name: "BacktrackPrimeLet".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: LocalId(0),
                        name: "n".to_owned(),
                        params: vec![],
                        body: HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(HirExpr::Prime(
                                Box::new(HirExpr::StateVar {
                                    var: VarId(0),
                                    span: sp(4),
                                }),
                                sp(4),
                            )),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(4),
                        },
                        span: sp(4),
                    }],
                    body: Box::new(HirExpr::Exists {
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(LocalId(1)),
                            set: Box::new(HirExpr::SetEnum(
                                vec![HirExpr::Int(1), HirExpr::Int(2)],
                                sp(4),
                            )),
                            span: sp(4),
                        }],
                        body: Box::new(HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(HirExpr::Prime(
                                        Box::new(HirExpr::StateVar {
                                            var: VarId(0),
                                            span: sp(4),
                                        }),
                                        sp(4),
                                    )),
                                    rhs: Box::new(HirExpr::LocalVar {
                                        local: LocalId(1),
                                        span: sp(4),
                                    }),
                                    span: sp(4),
                                },
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(HirExpr::Prime(
                                        Box::new(HirExpr::StateVar {
                                            var: VarId(1),
                                            span: sp(4),
                                        }),
                                        sp(4),
                                    )),
                                    rhs: Box::new(HirExpr::LocalVar {
                                        local: LocalId(0),
                                        span: sp(4),
                                    }),
                                    span: sp(4),
                                },
                            ],
                            sp(4),
                        )),
                        span: sp(4),
                    }),
                    span: sp(4),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: Some(OpId(1)),
        default_spec: None,
    });

    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, CfgFile::default(), [], 1).expect("init ctx");
    assert_eq!(
        eval.eval_op(&ctx, OpId(0), &[], None, false, &[]).unwrap(),
        Value::Bool(false)
    );

    let s0 = State(Box::from([Value::Int(0), Value::Int(0)]));
    let trs_empty = eval.generate_next(&ctx, OpId(1), &s0).unwrap();
    assert_eq!(trs_empty.len(), 0);

    let trs_bt = eval.generate_next(&ctx, OpId(2), &s0).unwrap();
    assert_eq!(trs_bt.len(), 2);
    assert_eq!(trs_bt[0].state.0[0], Value::Int(1));
    assert_eq!(trs_bt[0].state.0[1], Value::Int(2));
    assert_eq!(trs_bt[1].state.0[0], Value::Int(2));
    assert_eq!(trs_bt[1].state.0[1], Value::Int(3));
}

#[test]
#[allow(clippy::too_many_lines)]
fn bfs_lazy_trace_reconstructs_multistep_invariant_counterexample() {
    // Spec:
    //   VARIABLE x
    //   Init == x = 0
    //   Step == x < 4 /\ x' = x + 1
    //   Next == Step
    //   SmallX == x < 3
    // Must reconstruct the exact 4-state trace 0 -> 1 -> 2 -> 3 with action labels.
    let var_x = VarId(0);
    let spec = Arc::new(CompiledSpec {
        root_module: "LazyTrace".to_owned(),
        module_names: vec!["LazyTrace".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: vec![],
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::State,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(2),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(1),
                name: "Step".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(HirExpr::StateVar {
                                var: var_x,
                                span: sp(3),
                            }),
                            rhs: Box::new(HirExpr::Int(4)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(
                                Box::new(HirExpr::StateVar {
                                    var: var_x,
                                    span: sp(3),
                                }),
                                sp(3),
                            )),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: var_x,
                                    span: sp(3),
                                }),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(3),
                            }),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                )),
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            OpDef {
                id: OpId(2),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![],
                    span: sp(4),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
            OpDef {
                id: OpId(3),
                name: "SmallX".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::State,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(5),
                    }),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp(5),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(5),
            },
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: Some(OpId(0)),
        default_next: Some(OpId(2)),
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["SmallX".to_owned()],
        ..CfgFile::default()
    };
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, cfg, [], 2).expect("init ctx");
    let outcome = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    let CheckOutcome::Violated(
        eistla_ir::Violation::Invariant {
            name,
            in_init,
            trace,
        },
        _,
    ) = outcome
    else {
        panic!("expected invariant violation, got {outcome:?}");
    };
    assert_eq!(name, "SmallX");
    assert!(!in_init);
    assert_eq!(trace.len(), 4);
    assert_eq!(trace[0].state.0[0], Value::Int(0));
    assert_eq!(trace[1].state.0[0], Value::Int(1));
    assert_eq!(trace[2].state.0[0], Value::Int(2));
    assert_eq!(trace[3].state.0[0], Value::Int(3));
    assert_eq!(trace[0].action_label, "Initial predicate");
    assert_eq!(
        trace[1].action_label,
        "Next line 4, col 1 to line 4, col 20 of module LazyTrace"
    );
    assert_eq!(
        trace[3].action_label,
        "Next line 4, col 1 to line 4, col 20 of module LazyTrace"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn simulate_decomposes_and_exists_and_opcall_action_disjuncts() {
    // Spec modeling `SimNext`:
    //   VARIABLE x
    //   StepA == x' = x + 1
    //   StepB == x' = x + 2
    //   StepC == x' = x + 3
    //   Work  == StepA \/ StepB
    //   SimNext == (Work \/ StepC) /\ (x' # x)
    //   QStep == \E k \in {1, 2} : (x' = k) \/ (x' = k + 10)
    let var_x = VarId(0);
    let local_k = LocalId(0);
    let assign_x = |rhs: HirExpr, line: u32| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::Prime(
            Box::new(HirExpr::StateVar {
                var: var_x,
                span: sp(line),
            }),
            sp(line),
        )),
        rhs: Box::new(rhs),
        span: sp(line),
    };
    let unchanged_guard = HirExpr::BinOp {
        op: BinOp::Neq,
        lhs: Box::new(HirExpr::Prime(
            Box::new(HirExpr::StateVar {
                var: var_x,
                span: sp(5),
            }),
            sp(5),
        )),
        rhs: Box::new(HirExpr::StateVar {
            var: var_x,
            span: sp(5),
        }),
        span: sp(5),
    };

    let spec = Arc::new(CompiledSpec {
        root_module: "SimDisj".to_owned(),
        module_names: vec!["SimDisj".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: vec![],
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "StepA".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(assign_x(
                    HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::StateVar {
                            var: var_x,
                            span: sp(2),
                        }),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(2),
                    },
                    2,
                )),
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(1),
                name: "StepB".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(assign_x(
                    HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::StateVar {
                            var: var_x,
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(3),
                    },
                    3,
                )),
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            OpDef {
                id: OpId(2),
                name: "StepC".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(assign_x(
                    HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::StateVar {
                            var: var_x,
                            span: sp(4),
                        }),
                        rhs: Box::new(HirExpr::Int(3)),
                        span: sp(4),
                    },
                    4,
                )),
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
            OpDef {
                id: OpId(3),
                name: "Work".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::Or(
                    vec![
                        HirExpr::OpCall {
                            op: OpId(0),
                            args: vec![],
                            span: sp(4),
                        },
                        HirExpr::OpCall {
                            op: OpId(1),
                            args: vec![],
                            span: sp(4),
                        },
                    ],
                    sp(4),
                )),
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
            OpDef {
                id: OpId(4),
                name: "SimNext".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::Or(
                            vec![
                                HirExpr::OpCall {
                                    op: OpId(3),
                                    args: vec![],
                                    span: sp(5),
                                },
                                HirExpr::OpCall {
                                    op: OpId(2),
                                    args: vec![],
                                    span: sp(5),
                                },
                            ],
                            sp(5),
                        ),
                        unchanged_guard,
                    ],
                    sp(5),
                )),
                is_recursive: false,
                overridable: false,
                span: sp(5),
            },
            OpDef {
                id: OpId(5),
                name: "QStep".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::Exists {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(local_k),
                        set: Box::new(HirExpr::SetEnum(
                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                            sp(6),
                        )),
                        span: sp(6),
                    }],
                    body: Box::new(HirExpr::Or(
                        vec![
                            assign_x(
                                HirExpr::LocalVar {
                                    local: local_k,
                                    span: sp(6),
                                },
                                6,
                            ),
                            assign_x(
                                HirExpr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(HirExpr::LocalVar {
                                        local: local_k,
                                        span: sp(6),
                                    }),
                                    rhs: Box::new(HirExpr::Int(10)),
                                    span: sp(6),
                                },
                                6,
                            ),
                        ],
                        sp(6),
                    )),
                    span: sp(6),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(6),
            },
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: Some(OpId(4)),
        default_spec: None,
    });

    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, CfgFile::default(), [], 1).expect("init ctx");
    let s0 = State(Box::from([Value::Int(0)]));

    // Top-level `Or` (`Work \/ StepC`) with nested 0-ary `OpCall` (`Work == StepA \/ StepB`)
    // splits into 3 groups (StepA, StepB, StepC).
    let top_or_expr = HirExpr::Or(
        vec![
            HirExpr::OpCall {
                op: OpId(3),
                args: vec![],
                span: sp(5),
            },
            HirExpr::OpCall {
                op: OpId(2),
                args: vec![],
                span: sp(5),
            },
        ],
        sp(5),
    );
    let (split, groups) = eval
        .generate_next_disjuncts(&ctx, &top_or_expr, &s0)
        .unwrap();
    assert!(split);
    assert_eq!(groups.len(), 3);
    assert_eq!(groups[0][0].action_name.as_deref(), Some("StepA"));
    assert_eq!(groups[1][0].action_name.as_deref(), Some("StepB"));
    assert_eq!(groups[2][0].action_name.as_deref(), Some("StepC"));
    assert_eq!(groups[0][0].state.0[0], Value::Int(1));
    assert_eq!(groups[1][0].state.0[0], Value::Int(2));
    assert_eq!(groups[2][0].state.0[0], Value::Int(3));

    // Top-level `And` (`SimNext == (Work \/ StepC) /\ (x' # x)`) stays unsplit like TLC
    // `Tool.getActionsAppl`, returning 1 group with all 3 transitions.
    let sim_next_expr = HirExpr::OpCall {
        op: OpId(4),
        args: vec![],
        span: sp(5),
    };
    let (and_split, and_groups) = eval
        .generate_next_disjuncts(&ctx, &sim_next_expr, &s0)
        .unwrap();
    assert!(!and_split);
    assert_eq!(and_groups.len(), 1);
    assert_eq!(and_groups[0].len(), 3);

    // Single action `StepA` does NOT split and preserves its leaf action name.
    let single_expr = HirExpr::OpCall {
        op: OpId(0),
        args: vec![],
        span: sp(2),
    };
    let (single_split, single_groups) = eval
        .generate_next_disjuncts(&ctx, &single_expr, &s0)
        .unwrap();
    assert!(!single_split);
    assert_eq!(single_groups.len(), 1);
    assert_eq!(single_groups[0][0].action_name.as_deref(), Some("StepA"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn simulate_checks_invariants_and_action_props_on_all_sibling_transitions() {
    // Spec:
    //   VARIABLE x
    //   Init == x = 0
    //   Next == x' \in 1..50
    //   Bad37 == x # 37
    //   Box42 == [][x' # 42]_x
    // With traces = 1, depth = 1, workers = 1, SimulationWorker semantics must inspect all 50
    // sibling transitions of `Next` and catch both `Bad37` and `Box42` deterministically on step 1.
    let var_x = VarId(0);
    let spec = Arc::new(CompiledSpec {
        root_module: "SimSiblings".to_owned(),
        module_names: vec!["SimSiblings".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: vec![],
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::State,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(2),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Action,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: var_x,
                            span: sp(3),
                        }),
                        sp(3),
                    )),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::Int(50)),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            OpDef {
                id: OpId(2),
                name: "Bad37".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::State,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(4),
                    }),
                    rhs: Box::new(HirExpr::Int(37)),
                    span: sp(4),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
            OpDef {
                id: OpId(3),
                name: "Box42".to_owned(),
                module: ModuleId(0),
                params: vec![],
                level: OpLevel::Temporal,
                body: OpBody::Expr(HirExpr::BoxAction {
                    action: Box::new(HirExpr::BinOp {
                        op: BinOp::Neq,
                        lhs: Box::new(HirExpr::Prime(
                            Box::new(HirExpr::StateVar {
                                var: var_x,
                                span: sp(5),
                            }),
                            sp(5),
                        )),
                        rhs: Box::new(HirExpr::Int(42)),
                        span: sp(5),
                    }),
                    vars: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(5),
                    }),
                    span: sp(5),
                }),
                is_recursive: false,
                overridable: false,
                span: sp(5),
            },
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });

    let run_cfg = default_run_cfg(RunMode::Simulate {
        traces: 1,
        depth: 1,
    });

    // 1. Invariant violation across sibling transition x' = 37
    let inv_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["Bad37".to_owned()],
        ..CfgFile::default()
    };
    let eval_inv = HirEvaluator::new(Arc::clone(&spec));
    let ctx_inv = RuntimeContext::new(Arc::clone(&spec), inv_cfg, [], 1).expect("init ctx");
    match run_simulate(&eval_inv, &ctx_inv, &run_cfg) {
        CheckOutcome::Violated(
            eistla_ir::Violation::Invariant {
                name,
                in_init,
                trace,
            },
            stats,
        ) => {
            assert_eq!(name, "Bad37");
            assert!(!in_init);
            assert_eq!(trace.len(), 2);
            assert_eq!(trace[1].state.0[0], Value::Int(37));
            assert!(stats.states_checked >= 2);
        }
        other => panic!("expected invariant violation, got {other:?}"),
    }

    // 2. Action property violation across sibling transition x' = 42
    let prop_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["Box42".to_owned()],
        ..CfgFile::default()
    };
    let eval_prop = HirEvaluator::new(Arc::clone(&spec));
    let ctx_prop = RuntimeContext::new(spec, prop_cfg, [], 1).expect("init ctx");
    match run_simulate(&eval_prop, &ctx_prop, &run_cfg) {
        CheckOutcome::Violated(
            eistla_ir::Violation::ActionProperty {
                label,
                in_init,
                trace,
                ..
            },
            _,
        ) => {
            assert_eq!(label, "Box42");
            assert!(!in_init);
            assert_eq!(trace.len(), 2);
            assert_eq!(trace[1].state.0[0], Value::Int(42));
        }
        other => panic!("expected action property violation, got {other:?}"),
    }
}

#[test]
fn simulation_worker_streams_are_independent() {
    let mut rngs = derive_worker_rngs(1, 4);
    assert_eq!(rngs.len(), 4);
    let mut seen = HashSet::new();
    for rng in &mut rngs {
        for _ in 0..32 {
            let val = rng.next_u64();
            assert!(
                seen.insert(val),
                "worker Xoshiro256** stream overlapped at value {val:#x}"
            );
        }
    }
    assert_eq!(seen.len(), 128);
}

#[test]
#[allow(clippy::too_many_lines)]
fn action_constraint_pruning_all_transitions_is_not_deadlock() {
    let var_x = VarId(0);
    let x_expr = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_expr.clone()), sp(1));
    let step0 = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_expr.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_prime.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let step1_jump = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_expr.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_prime.clone()),
                rhs: Box::new(HirExpr::Int(5)),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let forbid_jump = HirExpr::BinOp {
        op: BinOp::Le,
        lhs: Box::new(HirExpr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(x_prime),
            rhs: Box::new(x_expr.clone()),
            span: sp(4),
        }),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(4),
    };

    let spec = Arc::new(CompiledSpec {
        root_module: "ActConstraintDeadlock".to_owned(),
        module_names: vec!["ActConstraintDeadlock".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_expr),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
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
                span: sp(2),
                body: OpBody::Expr(HirExpr::Or(vec![step0, step1_jump], sp(2))),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "ForbidJump".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(4),
                body: OpBody::Expr(forbid_jump),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        action_constraints: vec!["ForbidJump".to_owned()],
        ..CfgFile::default()
    };
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, cfg, [], 1).expect("init ctx");
    let mut run_cfg = default_run_cfg(RunMode::Check);
    run_cfg.check_deadlock = true;
    let outcome = run_bfs(&eval, &ctx, &run_cfg);
    let CheckOutcome::Success(stats) = outcome else {
        panic!("expected Success when ACTION_CONSTRAINT prunes all transitions, got {outcome:?}");
    };
    assert_eq!(stats.distinct_states, 2);
}

#[test]
#[allow(clippy::too_many_lines)]
fn simulate_retries_sibling_disjuncts_when_action_constraint_prunes_first() {
    let var_x = VarId(0);
    let x_expr = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_expr.clone()), sp(1));
    let act_a = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(x_prime.clone()),
        rhs: Box::new(HirExpr::Int(99)),
        span: sp(2),
    };
    let act_b = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(x_prime.clone()),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(3),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "SimDisjunctConstraint".to_owned(),
        module_names: vec!["SimDisjunctConstraint".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_expr),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "ActA".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(2),
                body: OpBody::Expr(act_a),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "ActB".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(3),
                body: OpBody::Expr(act_b),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(4),
                body: OpBody::Expr(HirExpr::Or(
                    vec![
                        HirExpr::OpCall {
                            op: OpId(1),
                            args: Vec::new(),
                            span: sp(4),
                        },
                        HirExpr::OpCall {
                            op: OpId(2),
                            args: Vec::new(),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                )),
                overridable: false,
            },
            OpDef {
                id: OpId(4),
                name: "NoNinetyNine".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(5),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(x_prime),
                    rhs: Box::new(HirExpr::Int(99)),
                    span: sp(5),
                }),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(3)),
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        action_constraints: vec!["NoNinetyNine".to_owned()],
        ..CfgFile::default()
    };
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, cfg, [], 1).expect("init ctx");
    for seed in 1..=8 {
        let mut run_cfg = default_run_cfg(RunMode::Simulate {
            traces: 4,
            depth: 5,
        });
        run_cfg.seed = seed;
        run_cfg.check_deadlock = true;
        let outcome = run_simulate(&eval, &ctx, &run_cfg);
        assert!(
            matches!(outcome, CheckOutcome::Success(_)),
            "seed {seed} must retry sibling ActB instead of false deadlock, got {outcome:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn liveness_always_or_until_accepts_counterexample_on_non_until_branch() {
    // Property: <>(p /\ []q). Negation is [](~p \/ <>~q).
    let p_var = VarId(0);
    let q_var = VarId(1);
    let p_expr = HirExpr::StateVar {
        var: p_var,
        span: sp(1),
    };
    let q_expr = HirExpr::StateVar {
        var: q_var,
        span: sp(1),
    };
    let vars_p = p_expr.clone();
    let flip_step = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(p_expr.clone()), sp(3))),
                rhs: Box::new(HirExpr::Not(Box::new(p_expr.clone()), sp(3))),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(q_expr.clone()), sp(3))),
                rhs: Box::new(HirExpr::Bool(true)),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let prop_expr = HirExpr::Eventually(
        Box::new(HirExpr::And(
            vec![p_expr, HirExpr::Always(Box::new(q_expr), sp(2))],
            sp(2),
        )),
        sp(2),
    );
    let spec = Arc::new(CompiledSpec {
        root_module: "LivenessOrUntil".to_owned(),
        module_names: vec!["LivenessOrUntil".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: vec![
            VarDecl {
                id: p_var,
                name: "p".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: q_var,
                name: "q".to_owned(),
                span: sp(1),
            },
        ],
        ops: vec![OpDef {
            id: OpId(0),
            name: "LiveProp".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Temporal,
            span: sp(2),
            body: OpBody::Expr(prop_expr),
            overridable: false,
        }],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, CfgFile::default(), [], 1).expect("init ctx");
    let props = vec![("LiveProp".to_owned(), OpId(0))];

    // Counterexample lasso: (p=FALSE, q=TRUE) looping forever violates <>(p /\ []q).
    let bad_graph = StateGraph {
        states: vec![State(Box::new([Value::Bool(false), Value::Bool(true)]))],
        init_indices: vec![0],
        adj: vec![vec![0]],
        edge_targets: std::collections::HashMap::new(),
    };
    let bad = check_liveness(&eval, &ctx, &bad_graph, &[], &props).expect("check bad");
    assert!(
        matches!(bad, Some(eistla_ir::Violation::Temporal { .. })),
        "expected Temporal violation on (p=FALSE, q=TRUE) loop, got {bad:?}"
    );

    // Counterexample: (p=TRUE, q=TRUE) -> (p=FALSE, q=FALSE) loop also violates <>(p /\ []q).
    let drop_q_graph = StateGraph {
        states: vec![
            State(Box::new([Value::Bool(true), Value::Bool(true)])),
            State(Box::new([Value::Bool(false), Value::Bool(false)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1], vec![1]],
        edge_targets: std::collections::HashMap::new(),
    };
    let drop_q = check_liveness(&eval, &ctx, &drop_q_graph, &[], &props).expect("check drop_q");
    assert!(
        matches!(drop_q, Some(eistla_ir::Violation::Temporal { .. })),
        "expected Temporal violation when q later becomes FALSE, got {drop_q:?}"
    );

    // Satisfying cycle with WF_p(flip_step): s0=(p=F,q=T) <-> s1=(p=T,q=T) prevents stuttering
    // in s0 and satisfies <>(p /\ []q).
    let fair_wf = vec![(false, vars_p, flip_step)];
    let good_graph = StateGraph {
        states: vec![
            State(Box::new([Value::Bool(false), Value::Bool(true)])),
            State(Box::new([Value::Bool(true), Value::Bool(true)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1], vec![0]],
        edge_targets: std::collections::HashMap::new(),
    };
    let good = check_liveness(&eval, &ctx, &good_graph, &fair_wf, &props).expect("check good");
    assert!(
        good.is_none(),
        "alternating fair (p=F,q=T)<->(p=T,q=T) must satisfy <>(p /\\ []q), got {good:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn indirect_cfg_override_updates_transitive_level_liveness_and_const_guard() {
    let var_x = VarId(0);
    let x_expr = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_expr.clone()), sp(1));
    let spec = Arc::new(CompiledSpec {
        root_module: "IndirectOverride".to_owned(),
        module_names: vec!["IndirectOverride".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: vec![ConstDecl {
            id: ConstId(0),
            op_id: OpId(6),
            name: "C".to_owned(),
            span: sp(7),
        }],
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_expr.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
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
                span: sp(3),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_prime.clone()),
                    rhs: Box::new(x_expr.clone()),
                    span: sp(3),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "Inner".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(4),
                body: OpBody::Expr(HirExpr::Bool(true)),
                overridable: true,
            },
            OpDef {
                id: OpId(3),
                name: "Wrapper".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(5),
                body: OpBody::Expr(HirExpr::OpCall {
                    op: OpId(2),
                    args: Vec::new(),
                    span: sp(5),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(4),
                name: "TempInner".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span: sp(6),
                body: OpBody::Expr(HirExpr::Eventually(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(x_expr),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(6),
                    }),
                    sp(6),
                )),
                overridable: false,
            },
            OpDef {
                id: OpId(5),
                name: "ActOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(7),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_prime),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(7),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(6),
                name: "C".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(7),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });

    // Indirect override Wrapper == Inner, Inner <- TempInner must classify as Temporal.
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![
            ConstBinding::Substitute {
                lhs: "Inner".to_owned(),
                rhs: "TempInner".to_owned(),
                line: 1,
            },
            ConstBinding::Assign {
                lhs: "C".to_owned(),
                value: CfgValue::Int(0),
                line: 2,
            },
        ],
        properties: vec!["Wrapper".to_owned()],
        ..CfgFile::default()
    };
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("init ctx");
    let outcome = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(
            outcome,
            CheckOutcome::Violated(eistla_ir::Violation::Temporal { ref names, .. }, _)
                if names == &vec!["Wrapper".to_owned()]
        ),
        "expected Temporal violation on Wrapper via indirect override, got {outcome:?}"
    );

    // Substituting a declared CONSTANT with an action operator must raise ConfigError (exit 151).
    let bad_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![ConstBinding::Substitute {
            lhs: "C".to_owned(),
            rhs: "ActOp".to_owned(),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let err = RuntimeContext::new(Arc::clone(&spec), bad_cfg, [], 1)
        .err()
        .expect("CONSTANT <- ActOp must fail config loading");
    assert!(matches!(err.kind, EvalErrorKind::ConfigError { .. }));

    // Leaving a declared CONSTANT unassigned must raise ConfigError (exit 151) like TLC.
    let unassigned_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let missing_err = RuntimeContext::new(spec, unassigned_cfg, [], 1)
        .err()
        .expect("unassigned CONSTANT must fail config loading");
    assert!(matches!(
        missing_err.kind,
        EvalErrorKind::ConfigError { .. }
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn hir_let_memoize_respects_cfg_action_override() {
    let var_x = VarId(0);
    let x_expr = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_expr.clone()), sp(1));
    let ok_local = LocalId(0);
    let fn_local = LocalId(1);
    let fn_param = LocalId(2);
    let make_branch = |val: i64| {
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_prime.clone()),
                    rhs: Box::new(HirExpr::Int(val)),
                    span: sp(5),
                },
                HirExpr::LocalVar {
                    local: ok_local,
                    span: sp(5),
                },
            ],
            sp(5),
        )
    };
    let next_body = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: fn_local,
                name: "f".to_owned(),
                params: vec![OpParam {
                    local: fn_param,
                    name: "u".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::OpCall {
                    op: OpId(1),
                    args: Vec::new(),
                    span: sp(4),
                },
                span: sp(4),
            },
            LocalOpDef {
                local: ok_local,
                name: "ok".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: fn_local,
                    args: vec![x_expr.clone()],
                    span: sp(4),
                },
                span: sp(4),
            },
        ],
        body: Box::new(HirExpr::Or(vec![make_branch(1), make_branch(2)], sp(5))),
        span: sp(5),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "LetOverride".to_owned(),
        module_names: vec!["LetOverride".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_expr.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "Op".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(3),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_expr),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                }),
                overridable: true,
            },
            OpDef {
                id: OpId(2),
                name: "ActOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(3),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x_prime),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(3),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(5),
                body: OpBody::Expr(next_body),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(3)),
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![ConstBinding::Substitute {
            lhs: "Op".to_owned(),
            rhs: "ActOp".to_owned(),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let ctx = RuntimeContext::new(spec, cfg, [], 1).expect("init ctx");
    let outcome = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(outcome, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "expected only 2 states (x=0, x=1) when Op <- ActOp, got {outcome:?}"
    );
}

struct HirFastBridge {
    hir: HirEvaluator,
}

impl crate::fast_ctx::FastSpecEvaluator for HirFastBridge {
    fn static_shapes(&self) -> &'static [&'static [StrId]] {
        &[]
    }

    fn memo_counts(&self) -> (usize, usize, usize) {
        let n = self.hir.spec().ops.len();
        (n, n, n)
    }

    fn generate_init_fast<'a>(
        &self,
        ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        init_op: OpId,
        emit: &mut (dyn FnMut(&[eistla_ir::AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
    ) -> eistla_ir::EvalResult<()> {
        let states = self.hir.generate_init(ctx.runtime(), init_op)?;
        for st in states {
            let mut row = Vec::with_capacity(st.0.len());
            for v in &st.0 {
                row.push(eistla_ir::AVal::from_value(v, ctx.shapes(), bump)?);
            }
            if !emit(&row)? {
                break;
            }
        }
        Ok(())
    }

    fn generate_next_fast<'a>(
        &self,
        ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        _cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
        next_op: OpId,
        cur: &[eistla_ir::AVal<'a>],
        emit: &mut crate::fast_ctx::FastTransitionSink<'a, '_>,
    ) -> eistla_ir::EvalResult<()> {
        let cur_vals: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
        let cur_state = State(cur_vals.into_boxed_slice());
        let trs = self.hir.generate_next(ctx.runtime(), next_op, &cur_state)?;
        for tr in trs {
            let mut next_av = Vec::with_capacity(tr.state.0.len());
            let mut changed = 0u128;
            for (idx, val) in tr.state.0.iter().enumerate() {
                let av = eistla_ir::AVal::from_value(val, ctx.shapes(), bump)?;
                if cur[idx].eq_val(av, ctx.shapes()) {
                    next_av.push(cur[idx]);
                } else {
                    if idx < 128 {
                        changed |= 1u128 << idx;
                    }
                    next_av.push(av);
                }
            }
            if !emit(&next_av, changed, tr.action_name.as_deref(), tr.span)? {
                break;
            }
        }
        Ok(())
    }

    fn eval_op_fast<'a>(
        &self,
        ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        mut cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
        op: OpId,
        cur: &[eistla_ir::AVal<'a>],
        next: Option<&[eistla_ir::AVal<'a>]>,
        in_prime: bool,
        args: &[eistla_ir::AVal<'a>],
    ) -> eistla_ir::EvalResult<eistla_ir::AVal<'a>> {
        let resolved = ctx.resolve_op(op);
        if args.is_empty()
            && ctx.can_memo_0(resolved, in_prime)
            && let Some(c) = cache.as_deref_mut()
            && let Some(hit) = c.get0(usize::from(resolved.0))
        {
            return Ok(hit);
        }
        let cur_vals: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
        let next_vals: Option<Vec<Option<Value>>> =
            next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
        let arg_vals: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
        let val = self.hir.eval_op(
            ctx.runtime(),
            op,
            &cur_vals,
            next_vals.as_deref(),
            in_prime,
            &arg_vals,
        )?;
        let out = eistla_ir::AVal::from_value(&val, ctx.shapes(), bump)?;
        if args.is_empty()
            && ctx.can_memo_0(resolved, in_prime)
            && let Some(c) = cache
        {
            c.put0(usize::from(resolved.0), out);
        }
        Ok(out)
    }

    fn eval_expr_fast<'a>(
        &self,
        ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
        bump: &'a eistla_ir::Bump,
        _cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
        expr: &HirExpr,
        cur: &[eistla_ir::AVal<'a>],
        next: Option<&[eistla_ir::AVal<'a>]>,
        in_prime: bool,
    ) -> eistla_ir::EvalResult<eistla_ir::AVal<'a>> {
        let cur_vals: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
        let next_vals: Option<Vec<Option<Value>>> =
            next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
        let val = self.hir.eval_hir(
            ctx.runtime(),
            expr,
            &cur_vals,
            next_vals.as_deref(),
            in_prime,
        )?;
        eistla_ir::AVal::from_value(&val, ctx.shapes(), bump)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn fast_bfs_inv_read_vars_and_skip_mutation_checks() {
    use crate::eval::{compute_op_read_vars, compute_side_effect_ops};
    use crate::fast_bfs::{build_fast_inv_checks, check_fast_invariants};
    use crate::fast_ctx::{FastEvalCtx, StateCacheStorage};
    use eistla_ir::{AVal, Bump};

    let intern = InternTable::new();
    let msg_id = intern.intern_str("assert failed");
    let x_expr = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let y_expr = HirExpr::StateVar {
        var: VarId(1),
        span: sp(2),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "InvSkip".to_owned(),
        module_names: vec!["InvSkip".to_owned()],
        strings: vec!["assert failed".to_owned()],
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "InvHelper".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(x_expr.clone()),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(2),
                }),
                overridable: true,
            },
            OpDef {
                id: OpId(1),
                name: "OverrideInv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(3),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(y_expr),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(3),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "ConstFalseInv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(4),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(4),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "AssertInv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(5),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(x_expr),
                            rhs: Box::new(HirExpr::Int(2)),
                            span: sp(5),
                        },
                        HirExpr::Str(msg_id),
                    ],
                    span: sp(5),
                }),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    let cfg = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "InvHelper".to_owned(),
            rhs: "OverrideInv".to_owned(),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let runtime = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("ctx");
    let side_fx = compute_side_effect_ops(&spec, runtime.op_overrides());
    let op_masks = compute_op_read_vars(&spec, runtime.op_overrides(), &side_fx);

    // InvHelper is overridden to OverrideInv (`y < 2`), so read_vars must track VarId(1), not VarId(0).
    let resolved_helper = runtime.resolve_op(OpId(0));
    assert_eq!(resolved_helper, OpId(1));
    assert_eq!(op_masks[0], (false, 1u128 << 1));
    assert_eq!(op_masks[1], (false, 1u128 << 1));
    assert_eq!(op_masks[2], (false, 0u128));
    assert!(op_masks[3].0); // Side-effect Assert must never be skippable.

    let fast_ctx = FastEvalCtx::new(&runtime, &[]).expect("fast ctx");
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(spec),
    };
    let bump = Bump::new();
    let mut cache_storage = StateCacheStorage::new(4, 4, 4);
    let mut cache = cache_storage.session(&bump);

    // Mutation A: const-false invariant (`read_vars == 0`, `skippable == true`) MUST still fail when `in_init == true`
    // even if `changed_vars == 0`.
    let const_invs = build_fast_inv_checks(&[("ConstFalseInv".to_owned(), OpId(2))], &op_masks);
    assert!(const_invs[0].skippable);
    assert_eq!(const_invs[0].read_vars, 0);
    let s_ok = [AVal::int(0), AVal::int(0)];
    let init_viol = check_fast_invariants(
        &bridge,
        &fast_ctx,
        &bump,
        &mut cache,
        &const_invs,
        &[],
        &s_ok,
        0,
        true,
        Vec::new,
    );
    assert!(matches!(
        init_viol,
        Some(eistla_ir::Violation::Invariant { in_init: true, .. })
    ));

    // Mutation B: overridden invariant (`y < 2`) catches violations when `changed_vars` includes bit 1,
    // and proves an omitted bit mutation (`changed_vars = 0`) skips it.
    let helper_invs =
        build_fast_inv_checks(&[("InvHelper".to_owned(), resolved_helper)], &op_masks);
    let s_bad_y = [AVal::int(0), AVal::int(5)];
    let v_caught = check_fast_invariants(
        &bridge,
        &fast_ctx,
        &bump,
        &mut cache,
        &helper_invs,
        &[],
        &s_bad_y,
        1u128 << 1,
        false,
        Vec::new,
    );
    assert!(matches!(
        v_caught,
        Some(eistla_ir::Violation::Invariant { in_init: false, .. })
    ));
    let v_mutated_zero = check_fast_invariants(
        &bridge,
        &fast_ctx,
        &bump,
        &mut cache,
        &helper_invs,
        &[],
        &s_bad_y,
        0,
        false,
        Vec::new,
    );
    assert!(v_mutated_zero.is_none());

    // Side-effect `AssertInv` is never skippable even when `changed_vars == 0` and `in_init == false`.
    let assert_invs = build_fast_inv_checks(&[("AssertInv".to_owned(), OpId(3))], &op_masks);
    assert!(!assert_invs[0].skippable);
    let s_bad_x = [AVal::int(5), AVal::int(0)];
    let assert_caught = check_fast_invariants(
        &bridge,
        &fast_ctx,
        &bump,
        &mut cache,
        &assert_invs,
        &[],
        &s_bad_x,
        0,
        false,
        Vec::new,
    );
    assert!(matches!(
        assert_caught,
        Some(eistla_ir::Violation::AssertFailure { .. })
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn fast_bfs_trace_entry_replay_and_symmetry_parity() {
    use crate::fast_bfs::run_fast_bfs;

    // 1. Symmetric exhaustive spec over model values {n1, n2, n3} and step counter `c \in 0..2`.
    let sym_intern = InternTable::new();
    let n1 = sym_intern.intern_atom("n1");
    let n2 = sym_intern.intern_atom("n2");
    let n3 = sym_intern.intern_atom("n3");
    let s_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let s_prime = HirExpr::Prime(Box::new(s_var.clone()), sp(1));
    let c_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let c_prime = HirExpr::Prime(Box::new(c_var.clone()), sp(1));

    let nodes_expr = HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp(2),
    };
    let p1 = LocalId(0);
    let p2 = LocalId(1);
    let sym_spec = Arc::new(CompiledSpec {
        root_module: "SymParity".to_owned(),
        module_names: vec!["SymParity".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "picked".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "step".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![ConstDecl {
            id: ConstId(0),
            name: "Nodes".to_owned(),
            op_id: OpId(0),
            span: sp(2),
        }],
        declared_atoms: vec!["n1".to_owned(), "n2".to_owned(), "n3".to_owned()],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Nodes".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Constant(ConstId(0)),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "Sym".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(3),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Permutations,
                    args: vec![nodes_expr.clone()],
                    span: sp(3),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(4),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(s_var.clone()),
                            rhs: Box::new(nodes_expr.clone()),
                            span: sp(4),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(c_var.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                )),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(5),
                body: OpBody::Expr(HirExpr::Exists {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(p2),
                        set: Box::new(nodes_expr),
                        span: sp(5),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Lt,
                                lhs: Box::new(c_var.clone()),
                                rhs: Box::new(HirExpr::Int(2)),
                                span: sp(5),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(s_prime.clone()),
                                rhs: Box::new(HirExpr::LocalVar {
                                    local: p2,
                                    span: sp(5),
                                }),
                                span: sp(5),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(c_prime.clone()),
                                rhs: Box::new(HirExpr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(c_var.clone()),
                                    rhs: Box::new(HirExpr::Int(1)),
                                    span: sp(5),
                                }),
                                span: sp(5),
                            },
                        ],
                        sp(5),
                    )),
                    span: sp(5),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(4),
                name: "NoAction".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(6),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(s_prime),
                    rhs: Box::new(s_var.clone()),
                    span: sp(6),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(5),
                name: "InvSmall".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(7),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(c_var.clone()),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(7),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(6),
                name: "MonotoneProp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span: sp(8),
                body: OpBody::Expr(HirExpr::BoxAction {
                    action: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(c_prime.clone()),
                        rhs: Box::new(c_var.clone()),
                        span: sp(8),
                    }),
                    vars: Box::new(HirExpr::Tuple(vec![s_var, c_var.clone()], sp(8))),
                    span: sp(8),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(7),
                name: "OnlyOneStep".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(9),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(c_prime),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(9),
                }),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(2)),
        default_next: Some(OpId(3)),
        default_spec: None,
    });
    let _ = (p1, n1, n2, n3);

    let sym_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        symmetry: Some("Sym".to_owned()),
        constants: vec![ConstBinding::Assign {
            lhs: "Nodes".to_owned(),
            value: CfgValue::Set(vec![
                CfgValue::ModelValue("n1".to_owned()),
                CfgValue::ModelValue("n2".to_owned()),
                CfgValue::ModelValue("n3".to_owned()),
            ]),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let hir_eval = HirEvaluator::new(Arc::clone(&sym_spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&sym_spec)),
    };
    let ctx_pass = RuntimeContext::new(Arc::clone(&sym_spec), sym_cfg.clone(), [], 1).expect("ctx");
    let run_1 = RunConfig {
        workers: 1,
        check_deadlock: false,
        ..default_run_cfg(RunMode::Check)
    };
    let run_4 = RunConfig {
        workers: 4,
        check_deadlock: false,
        ..default_run_cfg(RunMode::Check)
    };
    let ref_pass = run_bfs(&hir_eval, &ctx_pass, &run_1);
    let fast_1 = run_fast_bfs(&hir_eval, &bridge, &ctx_pass, &run_1);
    let fast_4 = run_fast_bfs(&hir_eval, &bridge, &ctx_pass, &run_4);
    match (&ref_pass, &fast_1, &fast_4) {
        (CheckOutcome::Success(r), CheckOutcome::Success(f1), CheckOutcome::Success(f4)) => {
            assert_eq!(f1.distinct_states, r.distinct_states);
            assert_eq!(f4.distinct_states, r.distinct_states);
            assert_eq!(f1.max_depth, r.max_depth);
        }
        other => panic!("expected identical passing symmetry runs, got {other:?}"),
    }

    // 2a. ACTION_CONSTRAINT pruning all transitions from c = 1 (`OnlyOneStep`: c' <= 1) MUST NOT trigger Deadlock.
    let mut ac_cfg = sym_cfg.clone();
    ac_cfg.action_constraints = vec!["OnlyOneStep".to_owned()];
    let ctx_ac = RuntimeContext::new(Arc::clone(&sym_spec), ac_cfg, [], 1).expect("ac ctx");
    let run_dl = RunConfig {
        workers: 4,
        check_deadlock: true,
        ..default_run_cfg(RunMode::Check)
    };
    let ref_ac = run_bfs(
        &hir_eval,
        &ctx_ac,
        &RunConfig {
            workers: 1,
            ..run_dl.clone()
        },
    );
    let fast_ac = run_fast_bfs(&hir_eval, &bridge, &ctx_ac, &run_dl);
    match (&ref_ac, &fast_ac) {
        (CheckOutcome::Success(r), CheckOutcome::Success(f)) => {
            assert_eq!(f.distinct_states, r.distinct_states);
            assert!(f.distinct_states >= 2);
        }
        other => {
            panic!("expected Success when ACTION_CONSTRAINT prunes all transitions, got {other:?}")
        }
    }

    // 2b. Genuine 0-successor Deadlock trace parity at c = 2 (`Next` produces no transitions).
    let dl_cfg = sym_cfg.clone();
    let ctx_dl = RuntimeContext::new(Arc::clone(&sym_spec), dl_cfg, [], 1).expect("dl ctx");
    let ref_dl = run_bfs(
        &hir_eval,
        &ctx_dl,
        &RunConfig {
            workers: 1,
            ..run_dl.clone()
        },
    );
    let fast_dl = run_fast_bfs(&hir_eval, &bridge, &ctx_dl, &run_dl);
    match (&ref_dl, &fast_dl) {
        (
            CheckOutcome::Violated(eistla_ir::Violation::Deadlock { trace: rt }, _),
            CheckOutcome::Violated(eistla_ir::Violation::Deadlock { trace: ft }, _),
        ) => {
            assert_eq!(ft.len(), rt.len());
            assert_eq!(ft.len(), 3);
            assert_eq!(ft.last().unwrap().state, rt.last().unwrap().state);
        }
        other => panic!("expected matching Deadlock traces, got {other:?}"),
    }

    // 3. Invariant violation trace parity across multi-step depth.
    let mut inv_cfg = sym_cfg.clone();
    inv_cfg.invariants = vec!["InvSmall".to_owned()];
    let ctx_inv = RuntimeContext::new(Arc::clone(&sym_spec), inv_cfg, [], 1).expect("inv ctx");
    let ref_inv = run_bfs(&hir_eval, &ctx_inv, &run_1);
    let fast_inv = run_fast_bfs(&hir_eval, &bridge, &ctx_inv, &run_4);
    match (&ref_inv, &fast_inv) {
        (
            CheckOutcome::Violated(eistla_ir::Violation::Invariant { trace: rt, .. }, _),
            CheckOutcome::Violated(eistla_ir::Violation::Invariant { trace: ft, .. }, _),
        ) => {
            assert_eq!(ft.len(), rt.len());
            assert_eq!(ft.len(), 3);
        }
        other => panic!("expected matching Invariant traces, got {other:?}"),
    }

    // 4. ActionProperty (`[][c' = c]_vars`) violation parity.
    let mut prop_cfg = sym_cfg;
    prop_cfg.properties = vec!["MonotoneProp".to_owned()];
    let ctx_prop = RuntimeContext::new(sym_spec, prop_cfg, [], 1).expect("prop ctx");
    let ref_prop = run_bfs(&hir_eval, &ctx_prop, &run_1);
    let fast_prop = run_fast_bfs(&hir_eval, &bridge, &ctx_prop, &run_4);
    match (&ref_prop, &fast_prop) {
        (
            CheckOutcome::Violated(eistla_ir::Violation::ActionProperty { trace: rt, .. }, _),
            CheckOutcome::Violated(eistla_ir::Violation::ActionProperty { trace: ft, .. }, _),
        ) => {
            assert_eq!(ft.len(), rt.len());
            assert_eq!(ft.len(), 2);
        }
        other => panic!("expected matching ActionProperty traces, got {other:?}"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn canonical_fp128_aval_incremental_s4_high_atoms_and_mutation() {
    use crate::symmetry::SymParentCache;
    use eistla_ir::{AVal, Bump, ShapeTable};

    let intern = InternTable::new();
    let f_k = intern.intern_str("k");
    let f_v = intern.intern_str("v");
    let a0 = intern.intern_atom("a0");
    let a1 = intern.intern_atom("a1");
    let a2 = intern.intern_atom("a2");
    let a3 = intern.intern_atom("a3");

    let bump = Bump::new();
    let shapes = ShapeTable::with_static_shapes(2, &[&[f_k, f_v]]);
    let shape_kv = shapes.intern_sorted(&[f_k, f_v]);

    // Build full S_4 symmetry group over {a0, a1, a2, a3} (24 permutations).
    let gen_cycle = Value::make_func(
        vec![
            (Value::Atom(a0), Value::Atom(a1)),
            (Value::Atom(a1), Value::Atom(a2)),
            (Value::Atom(a2), Value::Atom(a3)),
            (Value::Atom(a3), Value::Atom(a0)),
        ],
        sp(1),
    )
    .unwrap();
    let gen_swap = Value::make_func(
        vec![
            (Value::Atom(a0), Value::Atom(a1)),
            (Value::Atom(a1), Value::Atom(a0)),
        ],
        sp(1),
    )
    .unwrap();
    let sym_set = Value::make_set(vec![gen_cycle, gen_swap], sp(1)).unwrap();
    let group = SymmetryGroup::from_tla_set(&sym_set, 4, sp(1)).unwrap();
    assert_eq!(group.perms().len(), 24);

    // Rich state mixing scalars, empty set, dense<->sparse atom funcs, dense int func, and heavy set (wt > 8).
    let dense_fn = Value::make_func(
        vec![
            (Value::Atom(a0), Value::Int(10)),
            (Value::Atom(a1), Value::Int(20)),
        ],
        sp(1),
    )
    .unwrap();
    let dense_int_fn = Value::make_func(
        vec![
            (Value::Int(2), Value::Atom(a1)),
            (Value::Int(3), Value::Atom(a2)),
            (Value::Int(4), Value::Atom(a0)),
        ],
        sp(1),
    )
    .unwrap();
    let heavy_set_val = Value::make_set(
        (0..10)
            .map(|i| Value::make_record(vec![(f_k, Value::Atom(a2)), (f_v, Value::Int(i))]))
            .collect(),
        sp(1),
    )
    .unwrap();

    let state_vals = [
        Value::Int(7),
        Value::empty_set(),
        Value::Atom(a3),
        Value::make_record(vec![(f_k, Value::Atom(a1)), (f_v, Value::Int(9))]),
        dense_fn.clone(),
        dense_int_fn,
        heavy_set_val.clone(),
    ];
    let state_av: Vec<AVal<'_>> = state_vals
        .iter()
        .map(|v| AVal::from_value(v, &shapes, &bump).unwrap())
        .collect();
    assert!(matches!(state_av[4].to_value(&shapes), Value::AtomFunc(_)));

    let mut parent_var_fps = vec![0u128; state_av.len()];
    let (base_fp, win_perm) = group
        .canonical_fp128_aval_incremental(
            &state_av,
            None,
            u128::MAX,
            &shapes,
            None,
            &mut parent_var_fps,
        )
        .unwrap();

    // Check every perm in S_4 produces the exact same canonical fingerprint (including dense<->sparse flip!).
    let mut saw_sparse = false;
    for perm in group.perms() {
        let p_fn_val = dense_fn.permute(perm);
        if let Value::AtomFunc(entries) = &p_fn_val
            && entries.len() == 2
            && entries[1].0.0.saturating_sub(entries[0].0.0) > 1
        {
            saw_sparse = true;
        }
        let perm_av: Vec<AVal<'_>> = state_vals
            .iter()
            .map(|v| AVal::from_value(&v.permute(perm), &shapes, &bump).unwrap())
            .collect();
        let mut perm_fps = vec![0u128; state_av.len()];
        let (fp, _) = group
            .canonical_fp128_aval_incremental(
                &perm_av,
                None,
                u128::MAX,
                &shapes,
                None,
                &mut perm_fps,
            )
            .unwrap();
        assert_eq!(fp, base_fp);
    }
    assert!(
        saw_sparse,
        "permuting {{a0,a1}} across S_4 must exercise non-contiguous sparse atom keys"
    );

    // Verify seeded SymParentCache matches unseeded oracle across sibling transitions & record shape_kv reuse.
    let _ = shape_kv;
    let mut sym_cache = SymParentCache::new();
    sym_cache.begin_parent(
        group.perms().len(),
        state_av.len(),
        Some(win_perm),
        Some(&parent_var_fps),
    );
    let mut child_vals = state_vals.clone();
    child_vals[2] = Value::Atom(a0);
    let child_av: Vec<AVal<'_>> = child_vals
        .iter()
        .map(|v| AVal::from_value(v, &shapes, &bump).unwrap())
        .collect();
    let mut child_fps_cached = vec![0u128; child_av.len()];
    let (fp_cached, win_cached) = group
        .canonical_fp128_aval_incremental(
            &child_av,
            Some(&state_av),
            1u128 << 2,
            &shapes,
            Some(&mut sym_cache),
            &mut child_fps_cached,
        )
        .unwrap();

    let mut child_fps_oracle = vec![0u128; child_av.len()];
    let (fp_oracle, win_oracle) = group
        .canonical_fp128_aval_incremental(
            &child_av,
            None,
            u128::MAX,
            &shapes,
            None,
            &mut child_fps_oracle,
        )
        .unwrap();
    assert_eq!(fp_cached, fp_oracle);
    assert_eq!(win_cached, win_oracle);
    assert_eq!(child_fps_cached, child_fps_oracle);

    // Second child sharing the same parent exercises already-populated cache cells for unchanged vars.
    let mut sibling_vals = state_vals.clone();
    sibling_vals[0] = Value::Int(99);
    let sibling_av: Vec<AVal<'_>> = sibling_vals
        .iter()
        .map(|v| AVal::from_value(v, &shapes, &bump).unwrap())
        .collect();
    let mut sibling_fps = vec![0u128; sibling_av.len()];
    let (fp_c2, win_c2) = group
        .canonical_fp128_aval_incremental(
            &sibling_av,
            Some(&state_av),
            1u128 << 0,
            &shapes,
            Some(&mut sym_cache),
            &mut sibling_fps,
        )
        .unwrap();
    let (fp_c2_oracle, win_c2_oracle) = group
        .canonical_fp128_aval_incremental(&sibling_av, None, u128::MAX, &shapes, None, &mut [])
        .unwrap();
    assert_eq!(fp_c2, fp_c2_oracle);
    assert_eq!(win_c2, win_c2_oracle);

    // Mutation test: corrupt `changed_vars` by falsely clearing bit 2 on a child where var 2 changed (`a3 -> a1`)
    // while `state_av[2]` differs (`a3`). Note `val.bitwise_eq(p[v])` is false so force a cache hit with
    // a mutated parent where var 2 has same pointer-level/false changed_vars masking? Actually if changed_vars bit is 0,
    // `(changed_vars >> v) & 1 == 0` alone sets `unchanged = true`! Verify it hits the stale parent cache!
    let mut bad_child_vals = state_vals;
    bad_child_vals[2] = Value::Atom(a1);
    let bad_child_av: Vec<AVal<'_>> = bad_child_vals
        .iter()
        .map(|v| AVal::from_value(v, &shapes, &bump).unwrap())
        .collect();
    let (fp_bad_oracle, _) = group
        .canonical_fp128_aval_incremental(&bad_child_av, None, u128::MAX, &shapes, None, &mut [])
        .unwrap();
    assert_ne!(fp_bad_oracle, base_fp);
    let (fp_mutated_mask, _) = group
        .canonical_fp128_aval_incremental(
            &bad_child_av,
            Some(&state_av),
            0,
            &shapes,
            Some(&mut sym_cache),
            &mut [],
        )
        .unwrap();
    assert_ne!(
        fp_mutated_mask, fp_bad_oracle,
        "mutation of changed_vars mask to 0 must reuse stale parent cache and diverge from oracle"
    );

    // High atom IDs (>= 64) and empty set invariance.
    let high_intern = InternTable::new();
    for i in 0..64 {
        let _ = high_intern.intern_atom(&format!("pad{i}"));
    }
    let h0 = high_intern.intern_atom("h0");
    let h1 = high_intern.intern_atom("h1");
    let h64 = high_intern.intern_atom("h64");
    let h65 = high_intern.intern_atom("h65");
    assert!(h64.0 >= 64 && h65.0 >= 64);
    let high_swap = Value::make_func(
        vec![
            (Value::Atom(h64), Value::Atom(h65)),
            (Value::Atom(h65), Value::Atom(h64)),
        ],
        sp(1),
    )
    .unwrap();
    let lo_swap = Value::make_func(
        vec![
            (Value::Atom(h0), Value::Atom(h1)),
            (Value::Atom(h1), Value::Atom(h0)),
        ],
        sp(1),
    )
    .unwrap();
    let hi_group = SymmetryGroup::from_tla_set(
        &Value::make_set(vec![high_swap, lo_swap], sp(1)).unwrap(),
        68,
        sp(1),
    )
    .unwrap();
    let hi_s1 = [
        AVal::empty_set(),
        AVal::atom(h64),
        AVal::from_value(&heavy_set_val, &shapes, &bump).unwrap(),
        AVal::atom(h0),
    ];
    let hi_s2 = [
        AVal::empty_set(),
        AVal::atom(h65),
        AVal::from_value(&heavy_set_val, &shapes, &bump).unwrap(),
        AVal::atom(h1),
    ];
    assert_eq!(
        hi_group.canonical_fp128_aval(&hi_s1, &shapes).unwrap(),
        hi_group.canonical_fp128_aval(&hi_s2, &shapes).unwrap()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn state_cache_mru_fast_const_op_and_backed_spec_evaluator() {
    use crate::fast_ctx::{FastBackedSpecEvaluator, FastEvalCtx, StateCacheStorage};
    use eistla_ir::{AVal, Bump, ShapeTable};

    // 1. StateCache MRU order + Pass-2 structural equality check.
    let bump = Bump::new();
    let shapes = ShapeTable::empty();
    let mut storage = StateCacheStorage::new(1, 2, 2);
    let mut cache = storage.session(&bump);
    let s1_a = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &bump);
    let s1_b = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &bump); // equal, distinct pointer
    let s2 = AVal::make_seq(&[AVal::int(3)], &bump);
    assert!(!s1_a.bitwise_eq(s1_b));

    cache.put1(0, s1_a, AVal::int(100));
    cache.put1(0, s2, AVal::int(200));
    cache.put1(0, s1_a, AVal::int(300)); // Most recent entry for pointer `s1_a` is 300.
    assert!(
        cache
            .get1(0, s1_a, &shapes)
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 300)
    );
    assert!(
        cache
            .get1(0, s1_b, &shapes)
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 300)
    ); // Pass-2 structural hit in MRU order!
    assert!(cache.get1(0, AVal::int(7), &shapes).is_none());

    cache.put2(0, s1_a, AVal::int(1), AVal::int(11));
    cache.put2(0, s1_a, AVal::int(1), AVal::int(22));
    assert!(
        cache
            .get2(0, s1_b, AVal::int(1), &shapes)
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 22)
    );

    // 2. FastEvalCtx::fast_const_op with direct CONSTANT, Const <- ConstOp, and StateLevelOp <- StateOp.
    let x_expr = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let const_spec = Arc::new(CompiledSpec {
        root_module: "FastConstTest".to_owned(),
        module_names: vec!["FastConstTest".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                name: "C".to_owned(),
                op_id: OpId(0),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                name: "D".to_owned(),
                op_id: OpId(1),
                span: sp(1),
            },
        ],
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "C".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
            OpDef {
                id: OpId(1),
                name: "D".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(1)),
                overridable: true,
            },
            OpDef {
                id: OpId(2),
                name: "ConstOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::Const {
                        cid: ConstId(0),
                        op: OpId(0),
                        span: sp(2),
                    }),
                    rhs: Box::new(HirExpr::Int(5)),
                    span: sp(2),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "StateOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(3),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(x_expr),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(3),
                }),
                overridable: false,
            },
            OpDef {
                id: OpId(4),
                name: "OverridableZeroArgOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(4),
                body: OpBody::Expr(HirExpr::Int(0)),
                overridable: true,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    let cfg_const = CfgFile {
        constants: vec![
            ConstBinding::Assign {
                lhs: "C".to_owned(),
                value: CfgValue::Int(10),
                line: 1,
            },
            ConstBinding::Substitute {
                lhs: "D".to_owned(),
                rhs: "ConstOp".to_owned(),
                line: 2,
            },
        ],
        ..CfgFile::default()
    };
    let rt_const = RuntimeContext::new(Arc::clone(&const_spec), cfg_const, [], 1).expect("rt");
    let fctx_const = FastEvalCtx::new(&rt_const, &[]).expect("fctx");
    assert!(
        fctx_const
            .fast_const_op(OpId(0))
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 10)
    );
    assert!(
        fctx_const
            .fast_const_op(OpId(2))
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 15)
    );
    assert!(
        fctx_const
            .fast_const_op(OpId(1))
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 15)
    );
    assert!(
        fctx_const
            .fast_const_op(OpId(4))
            .is_some_and(|v| v.as_int(sp(1)).unwrap() == 0)
    );
    assert!(fctx_const.fast_const_op(OpId(3)).is_none());

    let cfg_state = CfgFile {
        constants: vec![
            ConstBinding::Assign {
                lhs: "C".to_owned(),
                value: CfgValue::Int(10),
                line: 1,
            },
            ConstBinding::Assign {
                lhs: "D".to_owned(),
                value: CfgValue::Int(20),
                line: 2,
            },
            ConstBinding::Substitute {
                lhs: "OverridableZeroArgOp".to_owned(),
                rhs: "StateOp".to_owned(),
                line: 3,
            },
        ],
        ..CfgFile::default()
    };
    let rt_state = RuntimeContext::new(const_spec, cfg_state, [], 1).expect("rt state");
    let fctx_state = FastEvalCtx::new(&rt_state, &[]).expect("fctx state");
    assert!(fctx_state.fast_const_op(OpId(4)).is_none());

    // 3. FastBackedSpecEvaluator parity on CounterFixture (eval_op, generate_init, generate_next).
    let fx = CounterFixture::new();
    let c_cfg = CfgFile {
        constants: vec![ConstBinding::Assign {
            lhs: "Max".to_owned(),
            value: CfgValue::Int(2),
            line: 1,
        }],
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let c_rt = RuntimeContext::new(Arc::clone(&fx.spec), c_cfg, [], 1).expect("counter rt");
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&fx.spec)),
    };
    let f_ctx = FastEvalCtx::new(&c_rt, &[]).expect("fast ctx");
    let backed = FastBackedSpecEvaluator::new(Arc::clone(&fx.spec), &bridge, f_ctx);
    let hir = HirEvaluator::new(fx.spec);

    let init_id = OpId(1);
    let next_id = OpId(4);
    let inits_fast = backed.generate_init(&c_rt, init_id).unwrap();
    let inits_hir = hir.generate_init(&c_rt, init_id).unwrap();
    assert_eq!(inits_fast, inits_hir);

    for st in &inits_fast {
        let nexts_fast = backed.generate_next(&c_rt, next_id, st).unwrap();
        let nexts_hir = hir.generate_next(&c_rt, next_id, st).unwrap();
        assert_eq!(
            nexts_fast.iter().map(|t| &t.state).collect::<Vec<_>>(),
            nexts_hir.iter().map(|t| &t.state).collect::<Vec<_>>()
        );
        let typeok_fast = backed
            .eval_op(&c_rt, OpId(10), &st.0, None, false, &[])
            .unwrap();
        let typeok_hir = hir
            .eval_op(&c_rt, OpId(10), &st.0, None, false, &[])
            .unwrap();
        assert_eq!(typeok_fast, typeok_hir);
    }
}

#[test]
fn fpset128_2048_shards_concurrent_resize_and_zero_sentinel_mutation() {
    let set = Arc::new(FpSet128::new());
    assert!(set.is_empty());
    assert!(!set.contains(0));

    // Keys targeting shard 0 (> DEFAULT_SHARD_CAPACITY = 64) force multi-generation shard resizes.
    let single_shard_key = |j: u64| -> u128 {
        let lo = j + 1;
        let hi = lo.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_right(17);
        u128::from(lo) | (u128::from(hi) << 64)
    };

    let threads = 6usize;
    let spread_per_thread = 6_000usize;
    let overlap_space = 10_000usize;
    let same_shard_count = 300u64;

    let mut handles = Vec::new();
    for tid in 0..threads {
        let s = Arc::clone(&set);
        handles.push(std::thread::spawn(move || {
            let mut newly_inserted = 0u64;
            if s.insert(0) {
                newly_inserted += 1;
            }
            for i in 0..spread_per_thread {
                let k = ((tid * 1_777 + i) % overlap_space) as u128;
                let fp = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 64)
                    | (k.wrapping_add(3).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    | (((k & 2047) << 53) & (u128::from(u64::MAX)));
                if s.insert(fp) {
                    newly_inserted += 1;
                }
            }
            for j in 0..same_shard_count {
                if s.insert(single_shard_key(j)) {
                    newly_inserted += 1;
                }
            }
            newly_inserted
        }));
    }

    let total_winners: u64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(set.len(), total_winners);
    assert!(!set.is_empty());
    assert!(set.contains(0));
    assert!(!set.insert(0));

    let mut expected = HashSet::new();
    expected.insert(0u128);
    for tid in 0..threads {
        for i in 0..spread_per_thread {
            let k = ((tid * 1_777 + i) % overlap_space) as u128;
            let fp = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 64)
                | (k.wrapping_add(3).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                | (((k & 2047) << 53) & (u128::from(u64::MAX)));
            expected.insert(fp);
        }
    }
    for j in 0..same_shard_count {
        expected.insert(single_shard_key(j));
    }
    assert_eq!(set.len(), u64::try_from(expected.len()).unwrap());
    for fp in expected {
        assert!(set.contains(fp), "missing fp across 2048-shard resizes");
        assert!(!set.insert(fp), "duplicate insert must return false");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn symmetry_all_moved_mask_active_len_and_high_atoms_mutation() {
    use crate::symmetry::SymParentCache;
    use eistla_ir::{AVal, Bump, ShapeTable};

    let intern = InternTable::new();
    let f_k = intern.intern_str("k");
    let f_v = intern.intern_str("v");
    let a0 = intern.intern_atom("a0");
    let a1 = intern.intern_atom("a1");
    let a2 = intern.intern_atom("a2");
    let a3 = intern.intern_atom("a3");
    let f_lo = intern.intern_atom("fixed_lo");
    for i in 0..64 {
        let _ = intern.intern_atom(&format!("pad_{i}"));
    }
    let h_moved0 = intern.intern_atom("h_moved0");
    let h_moved1 = intern.intern_atom("h_moved1");
    let h_fixed = intern.intern_atom("h_fixed");
    assert!(h_moved0.0 >= 64 && h_fixed.0 >= 64);

    let bump = Bump::new();
    let shapes = ShapeTable::with_static_shapes(2, &[&[f_k, f_v]]);

    // Group: S_4 over {a0..a3} x Z_2 over {h_moved0, h_moved1} => 48 perms (exercises active_len >= 4).
    let gen_cycle = Value::make_func(
        vec![
            (Value::Atom(a0), Value::Atom(a1)),
            (Value::Atom(a1), Value::Atom(a2)),
            (Value::Atom(a2), Value::Atom(a3)),
            (Value::Atom(a3), Value::Atom(a0)),
        ],
        sp(1),
    )
    .unwrap();
    let gen_swap = Value::make_func(
        vec![
            (Value::Atom(a0), Value::Atom(a1)),
            (Value::Atom(a1), Value::Atom(a0)),
        ],
        sp(1),
    )
    .unwrap();
    let gen_hi_swap = Value::make_func(
        vec![
            (Value::Atom(h_moved0), Value::Atom(h_moved1)),
            (Value::Atom(h_moved1), Value::Atom(h_moved0)),
        ],
        sp(1),
    )
    .unwrap();
    let sym_set = Value::make_set(vec![gen_cycle, gen_swap, gen_hi_swap], sp(1)).unwrap();
    let group = SymmetryGroup::from_tla_set(&sym_set, 72, sp(1)).unwrap();
    assert_eq!(group.perms().len(), 48);

    // Case 1: Heavy set containing moved low atoms {a0, a1} and fixed high atom h_fixed.
    // Even if collect_atoms_mask_until stopped right when any_moved_high wasn't hit or all moved
    // lo bits matched, active_len >= 4 branch must still match full canonical_fp128_aval.
    let heavy_moved = Value::make_set(
        (0..12)
            .map(|i| {
                let tag = if i % 2 == 0 { a0 } else { a1 };
                Value::make_record(vec![(f_k, Value::Atom(tag)), (f_v, Value::Int(i))])
            })
            .chain(std::iter::once(Value::make_record(vec![
                (f_k, Value::Atom(f_lo)),
                (f_v, Value::Atom(h_moved0)),
            ])))
            .collect(),
        sp(1),
    )
    .unwrap();
    // Case 2: Heavy set containing ONLY fixed low atom f_lo and fixed high atom h_fixed,
    // followed by a unmoved element — tests any_moved_high conservative flag & early return.
    let heavy_fixed_only = Value::make_set(
        (0..12)
            .map(|i| Value::make_record(vec![(f_k, Value::Atom(f_lo)), (f_v, Value::Int(i))]))
            .chain(std::iter::once(Value::make_record(vec![
                (f_k, Value::Atom(h_fixed)),
                (f_v, Value::Int(99)),
            ])))
            .collect(),
        sp(1),
    )
    .unwrap();

    let base_av = [
        AVal::atom(a3),
        AVal::from_value(&heavy_moved, &shapes, &bump).unwrap(),
        AVal::from_value(&heavy_fixed_only, &shapes, &bump).unwrap(),
        AVal::atom(h_moved1),
    ];
    let mut parent_var_fps = vec![0u128; base_av.len()];
    let (base_fp, win_perm) = group
        .canonical_fp128_aval_incremental(
            &base_av,
            None,
            u128::MAX,
            &shapes,
            None,
            &mut parent_var_fps,
        )
        .unwrap();
    assert_eq!(
        base_fp,
        group.canonical_fp128_aval(&base_av, &shapes).unwrap(),
        "incremental with all_moved_mask must equal non-incremental oracle"
    );

    // Orbit invariance across all 48 permutations.
    for perm in group.perms() {
        let perm_state: Vec<Value> = [
            Value::Atom(a3),
            heavy_moved.clone(),
            heavy_fixed_only.clone(),
            Value::Atom(h_moved1),
        ]
        .iter()
        .map(|v| v.permute(perm))
        .collect();
        let perm_av: Vec<AVal<'_>> = perm_state
            .iter()
            .map(|v| AVal::from_value(v, &shapes, &bump).unwrap())
            .collect();
        let mut p_fps = vec![0u128; perm_av.len()];
        let (p_fp, _) = group
            .canonical_fp128_aval_incremental(&perm_av, None, u128::MAX, &shapes, None, &mut p_fps)
            .unwrap();
        assert_eq!(p_fp, base_fp, "orbit invariance broken across 48 perms");
    }

    // Exercise SymParentCache reuse with changed_vars = bit 0 (vars 1..3 unchanged, wt > 8 cached).
    let mut cache = SymParentCache::new();
    cache.begin_parent(
        group.perms().len(),
        base_av.len(),
        Some(win_perm),
        Some(&parent_var_fps),
    );
    let child_av = [AVal::atom(a0), base_av[1], base_av[2], base_av[3]];
    let mut child_fps = vec![0u128; child_av.len()];
    let (inc_child_fp, _) = group
        .canonical_fp128_aval_incremental(
            &child_av,
            Some(&base_av),
            1u128 << 0,
            &shapes,
            Some(&mut cache),
            &mut child_fps,
        )
        .unwrap();
    let oracle_child_fp = group.canonical_fp128_aval(&child_av, &shapes).unwrap();
    assert_eq!(inc_child_fp, oracle_child_fp);

    // Mutation check: mutating an atom inside heavy_fixed_only from h_fixed -> h_moved0
    // MUST invalidate orbit identity (verifying high-atom detection cannot drop h_moved0).
    let mutated_heavy = Value::make_set(
        (0..12)
            .map(|i| Value::make_record(vec![(f_k, Value::Atom(f_lo)), (f_v, Value::Int(i))]))
            .chain(std::iter::once(Value::make_record(vec![
                (f_k, Value::Atom(h_moved0)),
                (f_v, Value::Int(99)),
            ])))
            .collect(),
        sp(1),
    )
    .unwrap();
    let mutated_av = [
        AVal::atom(a3),
        AVal::from_value(&heavy_moved, &shapes, &bump).unwrap(),
        AVal::from_value(&mutated_heavy, &shapes, &bump).unwrap(),
        AVal::atom(h_moved1),
    ];
    assert_ne!(
        group.canonical_fp128_aval(&mutated_av, &shapes).unwrap(),
        base_fp
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn fast_bfs_chunked_level_dup_cache_and_trace_reconstruction() {
    use crate::fast_bfs::run_fast_bfs;

    // Multi-level diamond DAG with >64 states/level (triggers LevelChunk boundaries,
    // worker-local dup_cache duplicate suppression, nosym fingerprinting, and multi-chunk traces):
    //   Init == x \in 0..149 /\ step = 0
    //   Next == step < 3 /\ step' = step + 1 /\ x' \in x .. (x + 3)
    //   InvHold == x < 160
    //   InvFail == x < 158  (violated at step = 3: 149 -> 152 -> 155 -> 158)
    let x_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_var.clone()), sp(1));
    let step_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let step_prime = HirExpr::Prime(Box::new(step_var.clone()), sp(1));

    let init_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(0)),
                    rhs: Box::new(HirExpr::Int(149)),
                    span: sp(2),
                }),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(step_var.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let next_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: Box::new(step_var.clone()),
                rhs: Box::new(HirExpr::Int(3)),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(step_prime),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(step_var.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(3),
                }),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(x_prime),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(x_var.clone()),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(x_var.clone()),
                        rhs: Box::new(HirExpr::Int(3)),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let inv_hold = HirExpr::BinOp {
        op: BinOp::Lt,
        lhs: Box::new(x_var.clone()),
        rhs: Box::new(HirExpr::Int(160)),
        span: sp(4),
    };
    let inv_fail = HirExpr::BinOp {
        op: BinOp::Lt,
        lhs: Box::new(x_var),
        rhs: Box::new(HirExpr::Int(158)),
        span: sp(5),
    };

    let spec = Arc::new(CompiledSpec {
        root_module: "ChunkDiamond".to_owned(),
        module_names: vec!["ChunkDiamond".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "step".to_owned(),
                span: sp(1),
            },
        ],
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
                span: sp(2),
                body: OpBody::Expr(init_expr),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(3),
                body: OpBody::Expr(next_expr),
                overridable: false,
            },
            OpDef {
                id: OpId(2),
                name: "InvHold".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(4),
                body: OpBody::Expr(inv_hold),
                overridable: false,
            },
            OpDef {
                id: OpId(3),
                name: "InvFail".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(5),
                body: OpBody::Expr(inv_fail),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });

    let hir_eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };

    // 1. Exhaustive passing check (exact distinct_states: 150 + 153 + 156 + 159 = 618).
    let cfg_pass = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["InvHold".to_owned()],
        ..CfgFile::default()
    };
    let ctx_pass = RuntimeContext::new(Arc::clone(&spec), cfg_pass, [], 1).expect("pass ctx");
    let run_1 = RunConfig {
        workers: 1,
        check_deadlock: false,
        ..default_run_cfg(RunMode::Check)
    };
    let run_4 = RunConfig {
        workers: 4,
        check_deadlock: false,
        ..default_run_cfg(RunMode::Check)
    };
    let ref_pass = run_bfs(&hir_eval, &ctx_pass, &run_1);
    let fast_1 = run_fast_bfs(&hir_eval, &bridge, &ctx_pass, &run_1);
    let fast_4 = run_fast_bfs(&hir_eval, &bridge, &ctx_pass, &run_4);
    match (&ref_pass, &fast_1, &fast_4) {
        (CheckOutcome::Success(r), CheckOutcome::Success(f1), CheckOutcome::Success(f4)) => {
            assert_eq!(r.distinct_states, 618);
            assert_eq!(f1.distinct_states, r.distinct_states);
            assert_eq!(f4.distinct_states, r.distinct_states);
            assert_eq!(f1.max_depth, r.max_depth);
            assert_eq!(f4.max_depth, r.max_depth);
            assert_eq!(r.max_depth, 3);
        }
        other => panic!("expected passing parity for 1w and 4w, got {other:?}"),
    }

    // 2. Depth-4 invariant violation across multiple chunks (valid trace 1 -> 2 -> 3 -> 4).
    let cfg_fail = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["InvFail".to_owned()],
        ..CfgFile::default()
    };
    let ctx_fail = RuntimeContext::new(Arc::clone(&spec), cfg_fail, [], 1).expect("fail ctx");
    for workers in [1usize, 4] {
        let out = run_fast_bfs(
            &hir_eval,
            &bridge,
            &ctx_fail,
            &RunConfig {
                workers,
                check_deadlock: false,
                ..default_run_cfg(RunMode::Check)
            },
        );
        match out {
            CheckOutcome::Violated(eistla_ir::Violation::Invariant { trace, .. }, _) => {
                assert_eq!(trace.len(), 4, "workers={workers} trace depth");
                let init_ok = hir_eval
                    .generate_init(&ctx_fail, OpId(0))
                    .unwrap()
                    .contains(&trace[0].state);
                assert!(init_ok, "trace[0] must satisfy Init");
                for pair in trace.windows(2) {
                    let succs = hir_eval
                        .generate_next(&ctx_fail, OpId(1), &pair[0].state)
                        .unwrap();
                    assert!(
                        succs.iter().any(|t| t.state == pair[1].state),
                        "trace step must be valid transition"
                    );
                }
                let final_inv = hir_eval
                    .eval_op(&ctx_fail, OpId(3), &trace[3].state.0, None, false, &[])
                    .unwrap();
                assert_eq!(final_inv, Value::Bool(false));
            }
            other => panic!("expected InvFail violation for workers={workers}, got {other:?}"),
        }
    }
}

#[allow(clippy::too_many_lines)]
fn make_plain_xor_test_spec() -> Arc<CompiledSpec> {
    let vars = vec![
        VarDecl {
            id: VarId(0),
            name: "a".to_owned(),
            span: sp(1),
        },
        VarDecl {
            id: VarId(1),
            name: "b".to_owned(),
            span: sp(1),
        },
        VarDecl {
            id: VarId(2),
            name: "c".to_owned(),
            span: sp(1),
        },
        VarDecl {
            id: VarId(3),
            name: "d".to_owned(),
            span: sp(1),
        },
    ];
    let range = |lo, hi| {
        Box::new(HirExpr::BinOp {
            op: BinOp::Range,
            lhs: Box::new(HirExpr::Int(lo)),
            rhs: Box::new(HirExpr::Int(hi)),
            span: sp(2),
        })
    };
    let eq_var = |v, e| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::StateVar {
            var: VarId(v),
            span: sp(2),
        }),
        rhs: e,
        span: sp(2),
    };
    let eq_prime_expr = |v, e| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::Prime(
            Box::new(HirExpr::StateVar {
                var: VarId(v),
                span: sp(3),
            }),
            sp(3),
        )),
        rhs: e,
        span: sp(3),
    };
    // Init == a \in 0..1 /\ b \in 0..1 /\ c = 0 /\ d = 0
    let init = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(2),
                }),
                rhs: range(0, 1),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(1),
                    span: sp(2),
                }),
                rhs: range(0, 1),
                span: sp(2),
            },
            eq_var(2, Box::new(HirExpr::Int(0))),
            eq_var(3, Box::new(HirExpr::Int(0))),
        ],
        sp(2),
    );
    // Next == (a' = 1 - a /\ c' \in 0..2 /\ UNCHANGED <<b, d>>) \/ (a' = b /\ b' = a /\ UNCHANGED <<c, d>>)
    let step1 = HirExpr::And(
        vec![
            eq_prime_expr(
                0,
                Box::new(HirExpr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
            ),
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: VarId(2),
                        span: sp(3),
                    }),
                    sp(3),
                )),
                rhs: range(0, 2),
                span: sp(3),
            },
            HirExpr::Unchanged(
                Box::new(HirExpr::Tuple(
                    vec![
                        HirExpr::StateVar {
                            var: VarId(1),
                            span: sp(3),
                        },
                        HirExpr::StateVar {
                            var: VarId(3),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                )),
                sp(3),
            ),
        ],
        sp(3),
    );
    let step2 = HirExpr::And(
        vec![
            eq_prime_expr(
                0,
                Box::new(HirExpr::StateVar {
                    var: VarId(1),
                    span: sp(4),
                }),
            ),
            eq_prime_expr(
                1,
                Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(4),
                }),
            ),
            HirExpr::Unchanged(
                Box::new(HirExpr::Tuple(
                    vec![
                        HirExpr::StateVar {
                            var: VarId(2),
                            span: sp(4),
                        },
                        HirExpr::StateVar {
                            var: VarId(3),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                )),
                sp(4),
            ),
        ],
        sp(4),
    );
    let mk_op = |id: u16, name: &str, level: OpLevel, expr: HirExpr, line: u32| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: vec![],
        is_recursive: false,
        overridable: false,
        level,
        body: OpBody::Expr(expr),
        span: sp(line),
    };
    let ops = vec![
        mk_op(0, "Init", OpLevel::State, init, 2),
        mk_op(
            1,
            "Next",
            OpLevel::Action,
            HirExpr::Or(vec![step1, step2], sp(3)),
            3,
        ),
    ];
    Arc::new(CompiledSpec {
        root_module: "PlainXor".to_owned(),
        module_names: vec!["PlainXor".to_owned()],
        strings: vec![],
        vars,
        constants: vec![],
        declared_atoms: vec![],
        ops,
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    })
}

#[test]
fn round4_plain_xor_incr_fp_parity_and_swap_sensitivity() {
    use crate::fast_bfs::{plain_state_fp_from_var_fps, run_fast_bfs};
    use eistla_ir::{AVal, ShapeTable, fingerprint128_aval_nosym, plain_var_contrib};

    let spec = make_plain_xor_test_spec();
    let hir_eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("ctx");
    let ref_out = run_bfs(&hir_eval, &ctx, &default_run_cfg(RunMode::Check));
    let expected = match ref_out {
        CheckOutcome::Success(s) => s,
        other => panic!("expected Success from ref BFS, got {other:?}"),
    };
    assert_eq!(expected.distinct_states, 12); // a \in 0..1, b \in 0..1, c \in 0..2, d = 0

    for workers in [1usize, 4] {
        let out = run_fast_bfs(
            &hir_eval,
            &bridge,
            &ctx,
            &RunConfig {
                workers,
                check_deadlock: false,
                ..default_run_cfg(RunMode::Check)
            },
        );
        match out {
            CheckOutcome::Success(s) => {
                assert_eq!(
                    s.distinct_states, expected.distinct_states,
                    "workers={workers}"
                );
                assert_eq!(s.max_depth, expected.max_depth, "workers={workers}");
            }
            other => panic!("expected Success for workers={workers}, got {other:?}"),
        }
    }

    // Mutation guard: incremental XOR updates match full recomputation & swapping two variables changes state FP.
    let shapes = ShapeTable::empty();
    let f0 = fingerprint128_aval_nosym(AVal::int(10), &shapes).unwrap();
    let f1 = fingerprint128_aval_nosym(AVal::int(20), &shapes).unwrap();
    let f2 = fingerprint128_aval_nosym(AVal::int(30), &shapes).unwrap();
    let base_fp = plain_state_fp_from_var_fps(&[f0, f1, f2]);
    let swapped_fp = plain_state_fp_from_var_fps(&[f1, f0, f2]);
    assert_ne!(
        base_fp, swapped_fp,
        "swapping vars must produce distinct FP"
    );
    let f2_new = fingerprint128_aval_nosym(AVal::int(99), &shapes).unwrap();
    let incr_fp = base_fp ^ plain_var_contrib(2, f2) ^ plain_var_contrib(2, f2_new);
    assert_eq!(incr_fp, plain_state_fp_from_var_fps(&[f0, f1, f2_new]));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round4_action_prop_stutter_cache_and_nonreflexive_violation() {
    use crate::eval::{
        compute_op_action_primed_vars, compute_side_effect_ops, expr_action_primed_vars_mask,
    };
    use crate::fast_bfs::run_fast_bfs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Spec: VARIABLES x, y; Init == x = 0 /\ y = 0; Next == UNCHANGED x /\ y' \in 0..1
    let vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp(1),
        },
    ];
    let x = || {
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(2),
        })
    };
    let x_p = || Box::new(HirExpr::Prime(x(), sp(2)));
    let y = || {
        Box::new(HirExpr::StateVar {
            var: VarId(1),
            span: sp(2),
        })
    };
    let y_p = || Box::new(HirExpr::Prime(y(), sp(2)));
    let init = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: x(),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: y(),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let next = HirExpr::And(
        vec![
            HirExpr::Unchanged(x(), sp(3)),
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: y_p(),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(0)),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(3),
                }),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let tuple_xy = HirExpr::Tuple(vec![*x(), *y()], sp(4));
    let prop_reflexive = HirExpr::BoxAction {
        action: Box::new(HirExpr::BinOp {
            op: BinOp::Ge,
            lhs: x_p(),
            rhs: x(),
            span: sp(4),
        }),
        vars: Box::new(tuple_xy.clone()),
        span: sp(4),
    };
    let prop_nonreflexive = HirExpr::BoxAction {
        action: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: x_p(),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: x(),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(5),
            }),
            span: sp(5),
        }),
        vars: Box::new(tuple_xy.clone()),
        span: sp(5),
    };
    // ParamPrimeHelper(v) == v' >= v (Prime(LocalVar) must mark action_primed unskippable)
    let param_helper_expr = HirExpr::BoxAction {
        action: Box::new(HirExpr::OpCall {
            op: OpId(4),
            args: vec![*x()],
            span: sp(6),
        }),
        vars: Box::new(tuple_xy),
        span: sp(6),
    };
    let ops = vec![
        OpDef {
            id: OpId(0),
            name: "Init".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::State,
            body: OpBody::Expr(init),
            span: sp(2),
        },
        OpDef {
            id: OpId(1),
            name: "Next".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::Action,
            body: OpBody::Expr(next),
            span: sp(3),
        },
        OpDef {
            id: OpId(2),
            name: "PropRefl".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::Temporal,
            body: OpBody::Expr(prop_reflexive),
            span: sp(4),
        },
        OpDef {
            id: OpId(3),
            name: "PropNonRefl".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::Temporal,
            body: OpBody::Expr(prop_nonreflexive),
            span: sp(5),
        },
        OpDef {
            id: OpId(4),
            name: "IncHelper".to_owned(),
            module: ModuleId(0),
            params: vec![OpParam {
                local: LocalId(0),
                name: "v".to_owned(),
                arity: 0,
            }],
            is_recursive: false,
            overridable: false,
            level: OpLevel::Action,
            body: OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Ge,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp(6),
                    }),
                    sp(6),
                )),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(6),
                }),
                span: sp(6),
            }),
            span: sp(6),
        },
        OpDef {
            id: OpId(5),
            name: "PropParam".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::Temporal,
            body: OpBody::Expr(param_helper_expr),
            span: sp(6),
        },
    ];
    let spec = Arc::new(CompiledSpec {
        root_module: "StutterCache".to_owned(),
        module_names: vec!["StutterCache".to_owned()],
        strings: vec![],
        vars,
        constants: vec![],
        declared_atoms: vec![],
        ops,
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    // Check primed var analysis: Param inside Prime must set unskippable = true.
    let overrides: Vec<OpId> = (0..spec.ops.len())
        .map(|i| OpId(u16::try_from(i).unwrap()))
        .collect();
    let side_fx = compute_side_effect_ops(&spec, &overrides);
    let (all_r, primed_r) = compute_op_action_primed_vars(&spec, &overrides, &side_fx);
    let OpBody::Expr(HirExpr::BoxAction {
        action: param_act, ..
    }) = &spec.op(OpId(5)).body
    else {
        unreachable!()
    };
    let (param_unskip, _) =
        expr_action_primed_vars_mask(&overrides, &side_fx, &all_r, &primed_r, 2, param_act);
    assert!(
        param_unskip,
        "Prime(LocalVar) must force action_skippable = false"
    );

    #[allow(clippy::items_after_statements)]
    // Counting wrapper for eval_expr_fast to prove reflexive action check runs at most once per parent.
    struct CountingBridge {
        inner: HirFastBridge,
        action_evals: AtomicUsize,
    }
    #[allow(clippy::items_after_statements)]
    impl crate::fast_ctx::FastSpecEvaluator for CountingBridge {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            self.inner.static_shapes()
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            self.inner.memo_counts()
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
            bump: &'a eistla_ir::Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[eistla_ir::AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
            bump: &'a eistla_ir::Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[eistla_ir::AVal<'a>],
            emit: &mut crate::fast_ctx::FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
            bump: &'a eistla_ir::Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[eistla_ir::AVal<'a>],
            next: Option<&[eistla_ir::AVal<'a>]>,
            in_prime: bool,
            args: &[eistla_ir::AVal<'a>],
        ) -> eistla_ir::EvalResult<eistla_ir::AVal<'a>> {
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a crate::fast_ctx::FastEvalCtx<'_>,
            bump: &'a eistla_ir::Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[eistla_ir::AVal<'a>],
            next: Option<&[eistla_ir::AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<eistla_ir::AVal<'a>> {
            if next.is_some() {
                self.action_evals.fetch_add(1, Ordering::Relaxed);
            }
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    let hir_eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge_refl = CountingBridge {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec)),
        },
        action_evals: AtomicUsize::new(0),
    };
    let ctx_refl = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec!["PropRefl".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let res_refl = run_fast_bfs(
        &hir_eval,
        &bridge_refl,
        &ctx_refl,
        &default_run_cfg(RunMode::Check),
    );
    match res_refl {
        CheckOutcome::Success(st) => assert_eq!(st.distinct_states, 3),
        other => panic!("expected Success for PropRefl, got {other:?}"),
    }
    // 3 states each have 2 non-stuttering transitions (6 total); root evaluates stutter once and children inherit `stutter_ok_bits` since `x` never changes (1 call, down from 3 in Round 4).
    assert_eq!(bridge_refl.action_evals.load(Ordering::Relaxed), 1);

    // Mutation guard: non-reflexive [][x' = x + 1]_<<x, y>> MUST STILL FAIL when only y changes!
    let ctx_bad = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec!["PropNonRefl".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let res_bad = run_fast_bfs(
        &hir_eval,
        &bridge_refl.inner,
        &ctx_bad,
        &default_run_cfg(RunMode::Check),
    );
    assert!(matches!(
        res_bad,
        CheckOutcome::Violated(
            eistla_ir::Violation::ActionProperty { in_init: false, .. },
            _
        )
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round4_masked_conjunct_invs_and_symmetry_tier0_cache() {
    use crate::fast_bfs::{build_fast_inv_checks_with_spec, check_fast_invariants};
    use crate::fast_ctx::{FastEvalCtx, StateCacheStorage};
    use crate::symmetry::SymParentCache;
    use eistla_ir::{AVal, AtomId, BuiltinOp, Bump};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    // Part 1: Masked multi-conjunct invariants (`conjunct_masks` + `eval_inv_masked_fast`).
    let vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp(1),
        },
    ];
    let inv_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Ge,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(2),
                }),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
            HirExpr::Builtin {
                op: BuiltinOp::Assert,
                args: vec![
                    HirExpr::BinOp {
                        op: BinOp::Ge,
                        lhs: Box::new(HirExpr::StateVar {
                            var: VarId(1),
                            span: sp(2),
                        }),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(2),
                    },
                    HirExpr::Str(StrId(0)),
                ],
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: Box::new(HirExpr::StateVar {
                    var: VarId(1),
                    span: sp(2),
                }),
                rhs: Box::new(HirExpr::Int(10)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let ops = vec![
        OpDef {
            id: OpId(0),
            name: "Init".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::State,
            body: OpBody::Expr(HirExpr::Bool(true)),
            span: sp(1),
        },
        OpDef {
            id: OpId(1),
            name: "Inv".to_owned(),
            module: ModuleId(0),
            params: vec![],
            is_recursive: false,
            overridable: false,
            level: OpLevel::State,
            body: OpBody::Expr(inv_expr),
            span: sp(2),
        },
    ];
    let spec = Arc::new(CompiledSpec {
        root_module: "MaskedInv".to_owned(),
        module_names: vec!["MaskedInv".to_owned()],
        strings: vec!["bad y".to_owned()],
        vars,
        constants: vec![],
        declared_atoms: vec![],
        ops,
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let overrides = [OpId(0), OpId(1)];
    let side_fx = [false, true];
    let op_masks = [(false, 0u128), (true, 0b11u128)];
    let invs = build_fast_inv_checks_with_spec(
        &spec,
        &overrides,
        &side_fx,
        &op_masks,
        &[("Inv".to_owned(), OpId(1))],
    );
    assert_eq!(
        invs[0].conjunct_masks,
        vec![(true, 0b01), (false, 0b10), (true, 0b10)]
    );

    #[allow(clippy::items_after_statements)]
    struct MockMaskedEval {
        inner: HirFastBridge,
        seen_masks: Mutex<Vec<u64>>,
        seen_full: AtomicUsize,
        ret_val: bool,
    }
    #[allow(clippy::items_after_statements)]
    impl crate::fast_ctx::FastSpecEvaluator for MockMaskedEval {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (2, 2, 2)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut crate::fast_ctx::FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            _op: OpId,
            _cur: &[AVal<'a>],
            _next: Option<&[AVal<'a>]>,
            _in_prime: bool,
            _args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.seen_full
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(AVal::bool_val(self.ret_val))
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
        fn eval_inv_masked_fast<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            _cur: &[AVal<'a>],
            conjunct_mask: u64,
        ) -> Option<eistla_ir::EvalResult<AVal<'a>>> {
            assert_eq!(op, OpId(1));
            self.seen_masks.lock().unwrap().push(conjunct_mask);
            Some(Ok(AVal::bool_val(self.ret_val)))
        }
    }

    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let fctx = FastEvalCtx::new(&ctx, &[]).unwrap();
    let bump = Bump::new();
    let mut storage = StateCacheStorage::new(2, 2, 2);
    let state = [AVal::int(1), AVal::int(2)];
    let mock_ok = MockMaskedEval {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec)),
        },
        seen_masks: Mutex::new(Vec::new()),
        seen_full: std::sync::atomic::AtomicUsize::new(0),
        ret_val: true,
    };
    {
        let mut sc = storage.session(&bump);
        assert!(
            check_fast_invariants(
                &mock_ok,
                &fctx,
                &bump,
                &mut sc,
                &invs,
                &[],
                &state,
                0b01,
                false,
                Vec::new
            )
            .is_none()
        );
        assert!(
            check_fast_invariants(
                &mock_ok,
                &fctx,
                &bump,
                &mut sc,
                &invs,
                &[],
                &state,
                0,
                false,
                Vec::new
            )
            .is_none()
        );
        assert!(
            check_fast_invariants(
                &mock_ok,
                &fctx,
                &bump,
                &mut sc,
                &invs,
                &[],
                &state,
                0b01,
                true,
                Vec::new
            )
            .is_none()
        );
    }
    assert_eq!(*mock_ok.seen_masks.lock().unwrap(), vec![0b011, 0b010]);
    assert_eq!(
        mock_ok.seen_full.load(std::sync::atomic::Ordering::Relaxed),
        1
    );

    let mock_fail = MockMaskedEval {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec)),
        },
        seen_masks: Mutex::new(Vec::new()),
        seen_full: std::sync::atomic::AtomicUsize::new(0),
        ret_val: false,
    };
    let mut sc = storage.session(&bump);
    assert!(matches!(
        check_fast_invariants(
            &mock_fail,
            &fctx,
            &bump,
            &mut sc,
            &invs,
            &[],
            &state,
            0b01,
            false,
            Vec::new
        ),
        Some(eistla_ir::Violation::Invariant { in_init: false, .. })
    ));

    // Part 2: SymmetryGroup tier == 0 cache across win_perm changes and tier-0 mutations.
    let (r0, r1, r2) = (AtomId(0), AtomId(1), AtomId(2));
    let swap01 = Value::make_func(
        vec![
            (Value::Atom(r0), Value::Atom(r1)),
            (Value::Atom(r1), Value::Atom(r0)),
            (Value::Atom(r2), Value::Atom(r2)),
        ],
        sp(1),
    )
    .unwrap();
    let cyc = Value::make_func(
        vec![
            (Value::Atom(r0), Value::Atom(r1)),
            (Value::Atom(r1), Value::Atom(r2)),
            (Value::Atom(r2), Value::Atom(r0)),
        ],
        sp(1),
    )
    .unwrap();
    let group = SymmetryGroup::from_tla_set(
        &Value::make_set(vec![swap01, cyc], sp(1)).unwrap(),
        3,
        sp(1),
    )
    .unwrap();
    let shapes = eistla_ir::ShapeTable::empty();
    let parent = [AVal::int(42), AVal::atom(r2), AVal::atom(r1)];
    let mut sym_cache = SymParentCache::new();
    let mut parent_var_fps = [0u128; 3];
    let (pfp, win_p) = group
        .canonical_fp128_aval_incremental(
            &parent,
            None,
            u128::MAX,
            &shapes,
            Some(&mut sym_cache),
            &mut parent_var_fps,
        )
        .unwrap();
    assert_ne!(win_p, 0);
    sym_cache.begin_parent(group.perms().len(), 3, Some(win_p), Some(&parent_var_fps));
    let child_same_t0 = [AVal::int(42), AVal::atom(r1), AVal::atom(r0)];
    let mut child_fps = [0u128; 3];
    let (cfp_same, _) = group
        .canonical_fp128_aval_incremental(
            &child_same_t0,
            Some(&parent),
            0b110,
            &shapes,
            Some(&mut sym_cache),
            &mut child_fps,
        )
        .unwrap();
    assert_eq!(
        cfp_same,
        group.canonical_fp128_aval(&child_same_t0, &shapes).unwrap()
    );
    assert_eq!(pfp, cfp_same);

    // Mutation guard: changing the tier-0 var MUST invalidate cached tier-0 FP.
    let child_diff_t0 = [AVal::int(43), AVal::atom(r1), AVal::atom(r0)];
    let (cfp_diff, _) = group
        .canonical_fp128_aval_incremental(
            &child_diff_t0,
            Some(&parent),
            0b111,
            &shapes,
            Some(&mut sym_cache),
            &mut child_fps,
        )
        .unwrap();
    assert_ne!(cfp_diff, cfp_same);
    assert_eq!(
        cfp_diff,
        group.canonical_fp128_aval(&child_diff_t0, &shapes).unwrap()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn round5_reflexive_stutter_and_action_prop_inheritance_mutations() {
    use eistla_ir::{AVal, Bump};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::eval::{RuntimeContext, expr_is_provably_reflexive_on_stutter};
    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink};

    let v_status = VarId(0);
    let v_other = VarId(1);
    let v_count = VarId(2);
    let s_rep = StrId(0);
    let s_up = StrId(1);

    let mk_spec = |ops: Vec<OpDef>, strings: Vec<String>| {
        Arc::new(CompiledSpec {
            root_module: "R5Test".to_owned(),
            module_names: vec!["R5Test".to_owned()],
            strings,
            vars: vec![
                VarDecl {
                    name: "a".to_owned(),
                    id: v_status,
                    span: sp(1),
                },
                VarDecl {
                    name: "b".to_owned(),
                    id: v_other,
                    span: sp(1),
                },
                VarDecl {
                    name: "c".to_owned(),
                    id: v_count,
                    span: sp(1),
                },
            ],
            constants: vec![ConstDecl {
                name: "C0".to_owned(),
                id: ConstId(0),
                op_id: OpId(0),
                span: sp(1),
            }],
            declared_atoms: Vec::new(),
            ops,
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        })
    };

    // Positive 1: (status = "repairing" /\ status' = "up") => TRUE_AT_RUNTIME (LHS false on stutter).
    let hands_over = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::StateVar {
                    var: v_status,
                    span: sp(2),
                }),
                rhs: Box::new(HirExpr::Str(s_rep)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(2),
                    }),
                    sp(2),
                )),
                rhs: Box::new(HirExpr::Str(s_up)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let pos_implication = HirExpr::Implies(
        Box::new(hands_over),
        Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(
                Box::new(HirExpr::StateVar {
                    var: v_other,
                    span: sp(3),
                }),
                sp(3),
            )),
            rhs: Box::new(HirExpr::Int(999)),
            span: sp(3),
        }),
        sp(3),
    );

    // Positive 2: (a' # a) => (b = 1) is provably reflexive on stutter.
    let pos_neq = HirExpr::Implies(
        Box::new(HirExpr::BinOp {
            op: BinOp::Neq,
            lhs: Box::new(HirExpr::Prime(
                Box::new(HirExpr::StateVar {
                    var: v_status,
                    span: sp(4),
                }),
                sp(4),
            )),
            rhs: Box::new(HirExpr::StateVar {
                var: v_status,
                span: sp(4),
            }),
            span: sp(4),
        }),
        Box::new(HirExpr::Bool(false)),
        sp(4),
    );

    // Negative 1: different vars (a = 1 /\ b' = 2) => (b = 999) is NOT provably false on stutter.
    let neg_diff_vars = HirExpr::Implies(
        Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(5),
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(5),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_other,
                            span: sp(5),
                        }),
                        sp(5),
                    )),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(5),
                },
            ],
            sp(5),
        )),
        Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::StateVar {
                var: v_other,
                span: sp(5),
            }),
            rhs: Box::new(HirExpr::Int(999)),
            span: sp(5),
        }),
        sp(5),
    );

    // Negative 2: potentially-erroring LHS even with RHS = TRUE must return false!
    let neg_div_zero = HirExpr::Implies(
        Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(6),
            }),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(6),
        }),
        Box::new(HirExpr::Bool(true)),
        sp(6),
    );

    // Negative 3: potentially-erroring conjunct BEFORE contradiction must return false.
    let neg_err_prefix = HirExpr::Implies(
        Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(HirExpr::FuncApp {
                        func: Box::new(HirExpr::StateVar {
                            var: v_status,
                            span: sp(7),
                        }),
                        args: vec![HirExpr::Int(1)],
                        span: sp(7),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(7),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(7),
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(7),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_status,
                            span: sp(7),
                        }),
                        sp(7),
                    )),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(7),
                },
            ],
            sp(7),
        )),
        Box::new(HirExpr::Bool(true)),
        sp(7),
    );

    // Negative 4: CONSTANT equality cannot be treated as literal contradiction.
    let neg_const_eq = HirExpr::Implies(
        Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(8),
                    }),
                    rhs: Box::new(HirExpr::Const {
                        cid: ConstId(0),
                        op: OpId(0),
                        span: sp(8),
                    }),
                    span: sp(8),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_status,
                            span: sp(8),
                        }),
                        sp(8),
                    )),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(8),
                },
            ],
            sp(8),
        )),
        Box::new(HirExpr::Bool(true)),
        sp(8),
    );

    let dummy_spec = mk_spec(
        vec![OpDef {
            name: "C0".to_owned(),
            id: OpId(0),
            module: ModuleId(0),
            params: Vec::new(),
            level: OpLevel::Constant,
            is_recursive: false,
            overridable: false,
            body: OpBody::Constant(ConstId(0)),
            span: sp(1),
        }],
        vec!["repairing".to_owned(), "up".to_owned()],
    );
    let overrides = [OpId(0)];
    assert!(expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &pos_implication
    ));
    assert!(expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &pos_neq
    ));
    assert!(!expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &neg_diff_vars
    ));
    assert!(!expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &neg_div_zero
    ));
    assert!(!expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &neg_err_prefix
    ));
    assert!(!expr_is_provably_reflexive_on_stutter(
        &dummy_spec,
        &overrides,
        &neg_const_eq
    ));

    // Part 2: `stutter_ok_bits` inheritance and invalidation when unprimed read var changes.
    // Variables: a (VarId(0)), b (VarId(1)), c (VarId(2)).
    // Property: [][a = 0 /\ b' = b]_<<a, b, c>> (not statically reflexive since `a` could be != 0).
    let build_prop_spec = |violate_at_leaf: bool| {
        let vars_tup = HirExpr::Tuple(
            vec![
                HirExpr::StateVar {
                    var: v_status,
                    span: sp(10),
                },
                HirExpr::StateVar {
                    var: v_other,
                    span: sp(10),
                },
                HirExpr::StateVar {
                    var: v_count,
                    span: sp(10),
                },
            ],
            sp(10),
        );
        let op_init = OpId(0);
        let op_next = OpId(1);
        let op_prop = OpId(2);
        let init_body = HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(11),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(11),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_other,
                        span: sp(11),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(11),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_count,
                        span: sp(11),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(11),
                },
            ],
            sp(11),
        );
        let inc_c = |from_c: i64, to_c: i64, req_a: i64, next_a: i64| {
            HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::StateVar {
                            var: v_status,
                            span: sp(12),
                        }),
                        rhs: Box::new(HirExpr::Int(req_a)),
                        span: sp(12),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::StateVar {
                            var: v_count,
                            span: sp(12),
                        }),
                        rhs: Box::new(HirExpr::Int(from_c)),
                        span: sp(12),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::Prime(
                            Box::new(HirExpr::StateVar {
                                var: v_status,
                                span: sp(12),
                            }),
                            sp(12),
                        )),
                        rhs: Box::new(HirExpr::Int(next_a)),
                        span: sp(12),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::Prime(
                            Box::new(HirExpr::StateVar {
                                var: v_count,
                                span: sp(12),
                            }),
                            sp(12),
                        )),
                        rhs: Box::new(HirExpr::Int(to_c)),
                        span: sp(12),
                    },
                    HirExpr::Unchanged(
                        Box::new(HirExpr::StateVar {
                            var: v_other,
                            span: sp(12),
                        }),
                        sp(12),
                    ),
                ],
                sp(12),
            )
        };
        let mut disj = vec![
            // (0,0,0) -> (0,0,1), (0,0,0) -> (0,0,2)
            inc_c(0, 1, 0, 0),
            inc_c(0, 2, 0, 0),
            // (0,0,1) -> (0,0,3) : inherits stutter_ok from (0,0,0)!
            inc_c(1, 3, 0, 0),
            // (0,0,1) -> (1,0,1) : a changes to 1 (invalidates stutter_ok on (1,0,1)!)
            inc_c(1, 1, 0, 1),
        ];
        if violate_at_leaf {
            // (1,0,1) -> (1,0,4) : c changes, `a` == 1 fails Prop's `a = 0`!
            disj.push(inc_c(1, 4, 1, 1));
        }
        let prop_action = HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(14),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(14),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_other,
                            span: sp(14),
                        }),
                        sp(14),
                    )),
                    rhs: Box::new(HirExpr::StateVar {
                        var: v_other,
                        span: sp(14),
                    }),
                    span: sp(14),
                },
            ],
            sp(14),
        );
        Arc::new(CompiledSpec {
            root_module: "R5StutterProp".to_owned(),
            module_names: vec!["R5StutterProp".to_owned()],
            strings: Vec::new(),
            vars: vec![
                VarDecl {
                    name: "a".to_owned(),
                    id: v_status,
                    span: sp(1),
                },
                VarDecl {
                    name: "b".to_owned(),
                    id: v_other,
                    span: sp(1),
                },
                VarDecl {
                    name: "c".to_owned(),
                    id: v_count,
                    span: sp(1),
                },
            ],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                OpDef {
                    name: "Init".to_owned(),
                    id: op_init,
                    module: ModuleId(0),
                    params: Vec::new(),
                    level: OpLevel::State,
                    is_recursive: false,
                    overridable: false,
                    body: OpBody::Expr(init_body),
                    span: sp(11),
                },
                OpDef {
                    name: "Next".to_owned(),
                    id: op_next,
                    module: ModuleId(0),
                    params: Vec::new(),
                    level: OpLevel::Action,
                    is_recursive: false,
                    overridable: false,
                    body: OpBody::Expr(HirExpr::Or(disj, sp(12))),
                    span: sp(12),
                },
                OpDef {
                    name: "Prop".to_owned(),
                    id: op_prop,
                    module: ModuleId(0),
                    params: Vec::new(),
                    level: OpLevel::Temporal,
                    is_recursive: false,
                    overridable: false,
                    body: OpBody::Expr(HirExpr::BoxAction {
                        action: Box::new(prop_action),
                        vars: Box::new(vars_tup),
                        span: sp(14),
                    }),
                    span: sp(14),
                },
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        })
    };

    #[allow(clippy::items_after_statements)]
    struct CountingFast {
        inner: HirFastBridge,
        action_evals: AtomicUsize,
    }
    #[allow(clippy::items_after_statements)]
    impl FastSpecEvaluator for CountingFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            self.inner.static_shapes()
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            self.inner.memo_counts()
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            if next.is_some() {
                self.action_evals.fetch_add(1, Ordering::Relaxed);
            }
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["Prop".to_owned()],
        ..CfgFile::default()
    };

    // Run without leaf violation: `(0,0,1) -> (0,0,3)` and `(0,0,1) -> (1,0,1)` skip Prop
    // because `(0,0,1)` inherits `stutter_ok_bits` from `(0,0,0)` (`a` unprimed, `b'` unchanged).
    let pass_spec = build_prop_spec(false);
    let pass_ctx = RuntimeContext::new(Arc::clone(&pass_spec), cfg.clone(), [], 1).unwrap();
    let pass_fast = CountingFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&pass_spec)),
        },
        action_evals: AtomicUsize::new(0),
    };
    let pass_out = run_fast_bfs(
        &pass_fast.inner.hir,
        &pass_fast,
        &pass_ctx,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(pass_out, CheckOutcome::Success(ref stats) if stats.distinct_states == 5),
        "expected Success(5), got {pass_out:?}"
    );
    assert_eq!(
        pass_fast.action_evals.load(Ordering::Relaxed),
        1,
        "child `(0,0,1)` must inherit `stutter_ok_bits` from `(0,0,0)` and avoid re-evaluating Prop"
    );

    // Run WITH leaf violation `(1,0,1) -> (1,0,4)`: because `a` changed in `(0,0,1) -> (1,0,1)`,
    // `(1,0,1)` MUST invalidate `stutter_ok_bits` and catch the Prop violation!
    let fail_spec = build_prop_spec(true);
    let fail_ctx = RuntimeContext::new(Arc::clone(&fail_spec), cfg, [], 1).unwrap();
    let fail_fast = CountingFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&fail_spec)),
        },
        action_evals: AtomicUsize::new(0),
    };
    let fail_out = run_fast_bfs(
        &fail_fast.inner.hir,
        &fail_fast,
        &fail_ctx,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(
            fail_out,
            CheckOutcome::Violated(eistla_ir::Violation::ActionProperty { .. }, _)
        ),
        "mutation where unprimed var `a` changed before stuttering child transition must still catch ActionProperty violation, got {fail_out:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn round5_sym_parent_cache_order_keys_fpset_growth_and_state_cache_get2() {
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable};
    use std::sync::Arc;

    use crate::fast_ctx::StateCacheStorage;
    use crate::fpset::FpSet128;
    use crate::symmetry::{SymParentCache, SymmetryGroup};

    // Part 1: SymParentCache order_keys caching + mutation when unchanged -> changed with atoms.
    let (r0, r1, r2) = (AtomId(0), AtomId(1), AtomId(2));
    let swap01 = Value::make_func(
        vec![
            (Value::Atom(r0), Value::Atom(r1)),
            (Value::Atom(r1), Value::Atom(r0)),
            (Value::Atom(r2), Value::Atom(r2)),
        ],
        sp(1),
    )
    .unwrap();
    let group =
        SymmetryGroup::from_tla_set(&Value::make_set(vec![swap01], sp(1)).unwrap(), 3, sp(1))
            .unwrap();
    let shapes = ShapeTable::empty();
    let bump = Bump::new();
    let no_atom_set =
        AVal::make_set(&[AVal::int(100), AVal::int(101)], &shapes, &bump, sp(1)).unwrap();
    assert!(no_atom_set.has_no_atoms());
    let parent = [no_atom_set, AVal::atom(r1), AVal::int(7)];
    let mut sym_cache = SymParentCache::new();
    let mut p_fps = [0u128; 3];
    let (_pfp, win_p) = group
        .canonical_fp128_aval_incremental(
            &parent,
            None,
            u128::MAX,
            &shapes,
            Some(&mut sym_cache),
            &mut p_fps,
        )
        .unwrap();
    sym_cache.begin_parent(group.perms().len(), 3, Some(win_p), Some(&p_fps));
    // Child keeps var 0 & var 1 unchanged, changes var 2.
    let c1 = [no_atom_set, AVal::atom(r1), AVal::int(8)];
    let mut c1_fps = [0u128; 3];
    let (fp1, _) = group
        .canonical_fp128_aval_incremental(
            &c1,
            Some(&parent),
            0b100,
            &shapes,
            Some(&mut sym_cache),
            &mut c1_fps,
        )
        .unwrap();
    assert_eq!(fp1, group.canonical_fp128_aval(&c1, &shapes).unwrap());

    // Mutation: var 0 changes to contain an atom, MUST recompute order_key instead of reusing tier 0!
    let with_atom_set =
        AVal::make_set(&[AVal::atom(r0), AVal::int(101)], &shapes, &bump, sp(1)).unwrap();
    assert!(!with_atom_set.has_no_atoms());
    let c2 = [with_atom_set, AVal::atom(r1), AVal::int(7)];
    sym_cache.begin_parent(group.perms().len(), 3, Some(win_p), Some(&p_fps));
    let (fp2, _) = group
        .canonical_fp128_aval_incremental(
            &c2,
            Some(&parent),
            0b001,
            &shapes,
            Some(&mut sym_cache),
            &mut c1_fps,
        )
        .unwrap();
    assert_eq!(fp2, group.canonical_fp128_aval(&c2, &shapes).unwrap());

    // Part 2: FpSet128 4x small-table growth and concurrent thread inserts.
    let fpset = Arc::new(FpSet128::new());
    for i in 1..=1000u128 {
        assert!(fpset.insert(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    }
    assert_eq!(fpset.len(), 1000);
    for i in 1..=1000u128 {
        assert!(!fpset.insert(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    }
    std::thread::scope(|s| {
        for tid in 0..4u128 {
            let set = Arc::clone(&fpset);
            s.spawn(move || {
                for j in 0..500u128 {
                    let fp = ((tid + 1) << 96) | (j + 1);
                    assert!(set.insert(fp));
                    assert!(!set.insert(fp));
                }
            });
        }
    });
    assert_eq!(fpset.len(), 3000);

    // Part 3: StateCache::get2 mixed `(large container, flat small key)` hit/miss behavior.
    let mut storage = StateCacheStorage::new(0, 0, 1);
    let mut sc = storage.session(&bump);
    let large_elems = [
        AVal::int(100),
        AVal::int(200),
        AVal::int(300),
        AVal::int(400),
        AVal::int(500),
    ];
    let large_a1 = AVal::make_set(&large_elems, &shapes, &bump, sp(1)).unwrap();
    let large_a2 = AVal::make_set(&large_elems, &shapes, &bump, sp(1)).unwrap();
    assert!(!large_a1.is_flat_small_key());
    assert!(!large_a1.bitwise_eq(large_a2));
    let small_k1 = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &bump);
    let small_k2 = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &bump);
    assert!(small_k1.is_flat_small_key());
    assert!(!small_k1.bitwise_eq(small_k2));

    let cached_val = AVal::int(777);
    sc.put2(0, large_a1, small_k1, cached_val);
    // Mixed hit: same pointer (`bitwise_eq`) on large arg0 + structurally equal flat small key on arg1.
    assert!(
        sc.get2(0, large_a1, small_k2, &shapes)
            .is_some_and(|v| v.bitwise_eq(cached_val))
    );
    // Miss when large arg0 has different pointer (avoids structural O(|large|) rescan).
    assert!(sc.get2(0, large_a2, small_k1, &shapes).is_none());
}

#[test]
#[allow(clippy::too_many_lines)]
fn round6_cross_memo0_l2_get1_get2_sym_variants_and_parent_shared_cloning() {
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable, StrId};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{
        CrossMemo0Table, CrossMemoArena, FastEvalCtx, FastSpecEvaluator, FastTransitionSink,
        StateCacheStorage,
    };
    use crate::symmetry::SymmetryGroup;

    let shapes = ShapeTable::empty();
    let sid = shapes.intern_sorted(&[StrId(0), StrId(1)]);

    // Part 1: CrossMemo0 L2 hit/miss/perm isolation/arena reset invariants.
    let mut l2_arena = CrossMemoArena::new();
    // Slots:
    //  0 -> eligible, depends only on var 0 (0b001)
    //  1 -> eligible, depends on vars {0, 2} (0b101)
    //  2 -> eligible, depends on no vars (0)
    //  3 -> ineligible (`false`, 0b001)
    let mut l2_table = CrossMemo0Table::new(vec![
        (true, 0b001),
        (true, 0b101),
        (true, 0),
        (false, 0b001),
    ]);
    assert!(l2_table.has_enabled_slots());
    let mut storage = StateCacheStorage::new(4, 2, 2);

    let fps_s1 = [100u128, 200u128, 300u128];
    let fps_s2_unread_var1_changed = [100u128, 999u128, 300u128];
    let fps_s3_var2_changed = [100u128, 200u128, 999u128];

    // State 1 populates L2 inside scratch bump `b1`. Note the returned value is an arena-backed
    // record so returning it safely after `b1` is dropped proves L2 cloned it into `l2_arena`!
    {
        let b1 = Bump::new();
        let rec0 = AVal::make_record_with_shape(sid, &[AVal::int(11), AVal::int(12)], &b1);
        let rec1 = AVal::make_record_with_shape(sid, &[AVal::int(21), AVal::int(22)], &b1);
        let mut sc = unsafe { storage.session_l2(&b1, &mut l2_table, &l2_arena, &fps_s1, 0) };
        sc.put0(0, rec0);
        sc.put0(1, rec1);
        sc.put0(2, AVal::int(77));
        sc.put0(3, AVal::int(88));
        assert!(sc.get0(0).is_some_and(|v| v.eq_val(rec0, &shapes)));
    }

    // State 2 with new bump `b2`: changes unread var 1 (`200 -> 999`). Slots 0, 1, 2 MUST hit L2;
    // slot 3 (`eligible = false`) MUST miss in L2!
    let b2 = Bump::new();
    {
        let oracle_rec0 = AVal::make_record_with_shape(sid, &[AVal::int(11), AVal::int(12)], &b2);
        let oracle_rec1 = AVal::make_record_with_shape(sid, &[AVal::int(21), AVal::int(22)], &b2);
        let mut sc = unsafe {
            storage.session_l2(
                &b2,
                &mut l2_table,
                &l2_arena,
                &fps_s2_unread_var1_changed,
                0,
            )
        };
        assert!(
            sc.get0(0)
                .is_some_and(|v| !v.is_immortal() && v.eq_val(oracle_rec0, &shapes))
        );
        assert!(sc.get0(1).is_some_and(|v| v.eq_val(oracle_rec1, &shapes)));
        assert!(sc.get0(2).is_some_and(|v| v.bitwise_eq(AVal::int(77))));
        assert!(sc.get0(3).is_none());
    }

    // Mutation guard: changing var 2 (`300 -> 999`) MUST miss multi-var slot 1 (`0b101`) while still hitting slot 0 (`0b001`).
    {
        let mut sc =
            unsafe { storage.session_l2(&b2, &mut l2_table, &l2_arena, &fps_s3_var2_changed, 0) };
        assert!(sc.get0(0).is_some());
        assert!(sc.get0(1).is_none());
    }

    // Mutation guard: changing Sym `perm_id` (`0 -> 1`) with identical `var_fps` MUST miss slots 0..=2!
    {
        let mut sc = unsafe { storage.session_l2(&b2, &mut l2_table, &l2_arena, &fps_s1, 1) };
        assert!(sc.get0(0).is_none());
        assert!(sc.get0(1).is_none());
        assert!(sc.get0(2).is_none());
    }

    // Mutation guard: `maybe_reset(0)` bumps `epoch` (`1 -> 2`), invalidating old entries cleanly!
    let old_gen = l2_arena.epoch();
    let _ = l2_arena.maybe_reset(0);
    assert_eq!(l2_arena.epoch(), old_gen + 1);
    assert_eq!(l2_arena.used_bytes(), 0);
    {
        let mut sc = unsafe { storage.session_l2(&b2, &mut l2_table, &l2_arena, &fps_s1, 0) };
        assert!(sc.get0(0).is_none());
        assert!(sc.get0(1).is_none());
        assert!(sc.get0(2).is_none());
    }

    // Part 2: StateCache::get1 / get2 MRU fast path + multi-way `get1_scan` / `get2_scan`.
    {
        let mut sc = storage.session(&b2);
        let older1 = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &b2);
        let older1_dup = AVal::make_seq(&[AVal::int(1), AVal::int(2)], &b2);
        let newest1 = AVal::int(42);
        sc.put1(0, older1, AVal::int(1001));
        sc.put1(0, newest1, AVal::int(1002));
        // MRU newest hit inline, plus multi-way bitwise & flat-small-key structural scan hits.
        assert!(
            sc.get1(0, newest1, &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(1002)))
        );
        assert!(
            sc.get1(0, older1, &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(1001)))
        );
        assert!(
            sc.get1(0, older1_dup, &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(1001)))
        );
        assert!(sc.get1(0, AVal::int(999), &shapes).is_none());

        sc.put2(0, older1, AVal::int(5), AVal::int(2001));
        sc.put2(0, newest1, AVal::int(6), AVal::int(2002));
        assert!(
            sc.get2(0, newest1, AVal::int(6), &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(2002)))
        );
        assert!(
            sc.get2(0, older1, AVal::int(5), &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(2001)))
        );
        assert!(
            sc.get2(0, older1_dup, AVal::int(5), &shapes)
                .is_some_and(|v| v.bitwise_eq(AVal::int(2001)))
        );
    }

    // Part 3: canonical_fp128_aval_incremental `<16, 16>`, `<64, 64>`, and `wide` (> 64) parity.
    let (a0, a1) = (AtomId(0), AtomId(1));
    let swap_sym = SymmetryGroup::from_tla_set(
        &Value::make_set(
            vec![
                Value::make_func(
                    vec![
                        (Value::Atom(a0), Value::Atom(a1)),
                        (Value::Atom(a1), Value::Atom(a0)),
                    ],
                    sp(1),
                )
                .unwrap(),
            ],
            sp(1),
        )
        .unwrap(),
        2,
        sp(1),
    )
    .unwrap();
    for n_vars in [5usize, 20usize, 66usize] {
        let vals: Vec<Value> = (0..n_vars)
            .map(|i| {
                if i % 3 == 0 {
                    Value::Atom(a1)
                } else {
                    Value::Int(i64::try_from(i).unwrap())
                }
            })
            .collect();
        let avals: Vec<AVal<'_>> = vals
            .iter()
            .map(|v| AVal::from_value(v, &shapes, &b2).unwrap())
            .collect();
        let mut out_fps = vec![0u128; n_vars];
        let (inc_fp, win_p) = swap_sym
            .canonical_fp128_aval_incremental(&avals, None, u128::MAX, &shapes, None, &mut out_fps)
            .unwrap();
        let base_fp = swap_sym.canonical_fp128_aval(&avals, &shapes).unwrap();
        assert_eq!(inc_fp, base_fp, "mismatch at n_vars={n_vars}");
        let mut cvals = avals.clone();
        cvals[n_vars - 1] = AVal::atom(a0);
        let mut cfps = vec![0u128; n_vars];
        let mut cache_p = crate::symmetry::SymParentCache::new();
        cache_p.begin_parent(swap_sym.perms().len(), n_vars, Some(win_p), Some(&out_fps));
        let (c_inc, _) = swap_sym
            .canonical_fp128_aval_incremental(
                &cvals,
                Some(&avals),
                if n_vars <= 64 {
                    1u128 << (n_vars - 1)
                } else {
                    u128::MAX
                },
                &shapes,
                Some(&mut cache_p),
                &mut cfps,
            )
            .unwrap();
        assert_eq!(
            c_inc,
            swap_sym.canonical_fp128_aval(&cvals, &shapes).unwrap()
        );
    }

    // Part 4: End-to-end run_fast_bfs with L2 memo0_slot_ops + parent-shared unchanged cloning.
    let v_x = VarId(0);
    let v_y = VarId(1);
    let v_big = VarId(2);
    let op_derived = OpId(0);
    let op_init = OpId(1);
    let op_next = OpId(2);
    let op_inv = OpId(3);
    let x_var = HirExpr::StateVar {
        var: v_x,
        span: sp(1),
    };
    let y_var = HirExpr::StateVar {
        var: v_y,
        span: sp(1),
    };
    let big_var = HirExpr::StateVar {
        var: v_big,
        span: sp(1),
    };

    // Derived == {x + 1, x + 2} (State op reading ONLY var 0; returns non-immediate heap set).
    let derived_body = HirExpr::SetEnum(
        vec![
            HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::Int(200)),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let spec_l2 = Arc::new(CompiledSpec {
        root_module: "R6L2Bfs".to_owned(),
        module_names: vec!["R6L2Bfs".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: v_x,
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: v_y,
                name: "y".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: v_big,
                name: "big".to_owned(),
                span: sp(1),
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: op_derived,
                name: "Derived".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(2),
                body: OpBody::Expr(derived_body),
                overridable: true,
            },
            OpDef {
                id: op_init,
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(3),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(x_var.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(y_var.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(big_var.clone()),
                            rhs: Box::new(HirExpr::SetEnum(
                                (100..=104).map(HirExpr::Int).collect(),
                                sp(3),
                            )),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                )),
                overridable: false,
            },
            OpDef {
                id: op_next,
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(4),
                body: OpBody::Expr(HirExpr::Or(
                    vec![
                        // Keep `x` & `big` unchanged across many `y` steps -> parent-shared clone + L2 hits!
                        HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Lt,
                                    lhs: Box::new(y_var.clone()),
                                    rhs: Box::new(HirExpr::Int(4)),
                                    span: sp(4),
                                },
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(HirExpr::Prime(Box::new(y_var.clone()), sp(4))),
                                    rhs: Box::new(HirExpr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(y_var.clone()),
                                        rhs: Box::new(HirExpr::Int(1)),
                                        span: sp(4),
                                    }),
                                    span: sp(4),
                                },
                                HirExpr::Unchanged(
                                    Box::new(HirExpr::Tuple(
                                        vec![x_var.clone(), big_var.clone()],
                                        sp(4),
                                    )),
                                    sp(4),
                                ),
                                HirExpr::BinOp {
                                    op: BinOp::In,
                                    lhs: Box::new(HirExpr::BinOp {
                                        op: BinOp::Add,
                                        lhs: Box::new(x_var.clone()),
                                        rhs: Box::new(HirExpr::Int(1)),
                                        span: sp(4),
                                    }),
                                    rhs: Box::new(HirExpr::OpCall {
                                        op: op_derived,
                                        args: Vec::new(),
                                        span: sp(4),
                                    }),
                                    span: sp(4),
                                },
                            ],
                            sp(4),
                        ),
                        // Also bump `x` to 1 once -> verifies L2 misses properly on `x` change!
                        HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(x_var.clone()),
                                    rhs: Box::new(HirExpr::Int(0)),
                                    span: sp(5),
                                },
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(HirExpr::Prime(Box::new(x_var), sp(5))),
                                    rhs: Box::new(HirExpr::Int(1)),
                                    span: sp(5),
                                },
                                HirExpr::Unchanged(
                                    Box::new(HirExpr::Tuple(
                                        vec![y_var.clone(), big_var.clone()],
                                        sp(5),
                                    )),
                                    sp(5),
                                ),
                            ],
                            sp(5),
                        ),
                    ],
                    sp(4),
                )),
                overridable: false,
            },
            OpDef {
                id: op_inv,
                name: "Inv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(6),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(HirExpr::Int(2)),
                            rhs: Box::new(HirExpr::OpCall {
                                op: op_derived,
                                args: Vec::new(),
                                span: sp(6),
                            }),
                            span: sp(6),
                        },
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(HirExpr::Int(102)),
                            rhs: Box::new(big_var),
                            span: sp(6),
                        },
                    ],
                    sp(6),
                )),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(op_init),
        default_next: Some(op_next),
        default_spec: None,
    });

    #[allow(clippy::items_after_statements)]
    struct L2MockFast {
        inner: HirFastBridge,
        derived_evals: AtomicUsize,
    }
    #[allow(clippy::items_after_statements)]
    impl FastSpecEvaluator for L2MockFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            self.inner.static_shapes()
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (4, 0, 0)
        }
        fn memo0_slot_deps(&self) -> &'static [crate::fast_ctx::Memo0Dep] {
            static DEPS: [crate::fast_ctx::Memo0Dep; 1] = [crate::fast_ctx::Memo0Dep::Op(OpId(0))];
            &DEPS
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            let _ = self.eval_op_fast(ctx, bump, Some(cache), OpId(0), cur, None, false, &[])?;
            self.inner.generate_next_fast(
                ctx,
                bump,
                cache,
                next_op,
                cur,
                &mut |nv, chg, lbl, spn| {
                    // Reuse `cur[2]` pointer when structurally unchanged to exercise `parent_cloned_in_out`.
                    let mut row = nv.to_vec();
                    let mut actual_chg = chg;
                    if row.len() == 3 && row[2].eq_val(cur[2], ctx.shapes()) {
                        row[2] = cur[2];
                        actual_chg &= !(1u128 << 2);
                    }
                    emit(&row, actual_chg, lbl, spn)
                },
            )
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            mut cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            if op == OpId(0)
                && args.is_empty()
                && ctx.can_memo_0(ctx.resolve_op(op), in_prime)
                && let Some(c) = cache.as_deref_mut()
                && let Some(hit) = c.get0(0)
            {
                return Ok(hit);
            }
            if op == OpId(0) {
                self.derived_evals.fetch_add(1, Ordering::Relaxed);
            }
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    let cfg_pass = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx_pass = RuntimeContext::new(Arc::clone(&spec_l2), cfg_pass.clone(), [], 1).unwrap();
    let mock_seq = L2MockFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_l2)),
        },
        derived_evals: AtomicUsize::new(0),
    };
    let ref_out = run_bfs(
        &mock_seq.inner.hir,
        &ctx_pass,
        &RunConfig {
            check_deadlock: false,
            ..default_run_cfg(RunMode::Check)
        },
    );
    let fast_out_1 = run_fast_bfs(
        &mock_seq.inner.hir,
        &mock_seq,
        &ctx_pass,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    let mock_par = L2MockFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_l2)),
        },
        derived_evals: AtomicUsize::new(0),
    };
    let fast_out_4 = run_fast_bfs(
        &mock_par.inner.hir,
        &mock_par,
        &ctx_pass,
        &RunConfig {
            check_deadlock: false,
            workers: 4,
            ..default_run_cfg(RunMode::Check)
        },
    );
    match (&ref_out, &fast_out_1, &fast_out_4) {
        (CheckOutcome::Success(r), CheckOutcome::Success(f1), CheckOutcome::Success(f4)) => {
            assert_eq!(f1.distinct_states, r.distinct_states);
            assert_eq!(f4.distinct_states, r.distinct_states);
            assert_eq!(f1.distinct_states, 10);
        }
        other => panic!("expected matching 10-state Success runs, got {other:?}"),
    }
    // There are 10 states across x \in {0, 1}, so with L2 enabled on single worker,
    // `Derived` is evaluated ONLY ONCE per distinct `x` value (<= 2 times vs 10 states)!
    assert_eq!(
        mock_seq.derived_evals.load(Ordering::Relaxed),
        2,
        "L2 CrossMemo0 must deduplicate `Derived` across states sharing `x`"
    );

    // Mutation guard: enabling Invariant `Inv` (`2 \in Derived /\ 102 \in big`) MUST detect violation
    // when `x` starts at `0` (`Derived = {1, 200}` lacks `2`)!
    let mut cfg_inv = cfg_pass;
    cfg_inv.invariants = vec!["Inv".to_owned()];
    let ctx_inv = RuntimeContext::new(Arc::clone(&spec_l2), cfg_inv, [], 1).unwrap();
    let inv_out = run_fast_bfs(
        &mock_seq.inner.hir,
        &mock_seq,
        &ctx_inv,
        &RunConfig {
            check_deadlock: false,
            workers: 2,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert!(
        matches!(
            inv_out,
            CheckOutcome::Violated(eistla_ir::Violation::Invariant { .. }, _)
        ),
        "expected Inv violation, got {inv_out:?}"
    );
}

#[test]
#[allow(clippy::items_after_statements, clippy::too_many_lines)]
fn fast_bfs_memo0_rejects_action_level_op_killer() {
    use eistla_ir::{AVal, Bump};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::eval::{compute_op_read_vars, compute_side_effect_ops};
    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink, Memo0Dep};

    let (vx, vy) = (VarId(0), VarId(1));
    let (xv, yv) = (
        HirExpr::StateVar {
            var: vx,
            span: sp(1),
        },
        HirExpr::StateVar {
            var: vy,
            span: sp(1),
        },
    );
    let act_derived = OpDef {
        id: OpId(0),
        name: "ActDerived".to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: true,
        level: OpLevel::Action,
        span: sp(2),
        body: OpBody::Expr(HirExpr::If {
            cond: Box::new(HirExpr::Bool(false)),
            then_br: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(2),
            }),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(xv.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            }),
            span: sp(2),
        }),
        overridable: false,
    };
    let init_def = OpDef {
        id: OpId(1),
        name: "Init".to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level: OpLevel::State,
        span: sp(3),
        body: OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(xv.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(yv.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                },
            ],
            sp(3),
        )),
        overridable: false,
    };
    let next_def = OpDef {
        id: OpId(2),
        name: "Next".to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level: OpLevel::Action,
        span: sp(4),
        body: OpBody::Expr(HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(yv.clone()),
                            rhs: Box::new(HirExpr::Int(4)),
                            span: sp(4),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(yv.clone()), sp(4))),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(yv.clone()),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(4),
                            }),
                            span: sp(4),
                        },
                        HirExpr::Unchanged(Box::new(xv.clone()), sp(4)),
                    ],
                    sp(4),
                ),
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(xv.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(5),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(xv), sp(5))),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(5),
                        },
                        HirExpr::Unchanged(Box::new(yv), sp(5)),
                    ],
                    sp(5),
                ),
            ],
            sp(4),
        )),
        overridable: false,
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "ActL2Killer".to_owned(),
        module_names: vec!["ActL2Killer".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: vx,
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: vy,
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![act_derived, init_def, next_def],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(1)),
        default_next: Some(OpId(2)),
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let fx = compute_side_effect_ops(&spec, ctx.op_overrides());
    let rv = compute_op_read_vars(&spec, ctx.op_overrides(), &fx);
    assert_eq!(rv[0], (false, 1u128));
    assert_eq!(ctx.eff_levels()[0], OpLevel::Action);

    struct MockActFast {
        inner: HirFastBridge,
        evals: AtomicUsize,
    }
    impl FastSpecEvaluator for MockActFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            self.inner.static_shapes()
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (1, 0, 0)
        }
        fn memo0_slot_deps(&self) -> &'static [Memo0Dep] {
            static DEPS: [Memo0Dep; 1] = [Memo0Dep::Op(OpId(0))];
            &DEPS
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            let _ = self.eval_op_fast(ctx, bump, Some(cache), OpId(0), cur, None, false, &[])?;
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            mut cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            if op == OpId(0)
                && let Some(c) = cache.as_deref_mut()
                && let Some(hit) = c.get0(0)
            {
                return Ok(hit);
            }
            if op == OpId(0) {
                self.evals.fetch_add(1, Ordering::Relaxed);
            }
            let val = self.inner.eval_op_fast(
                ctx,
                bump,
                cache.as_deref_mut(),
                op,
                cur,
                next,
                in_prime,
                args,
            )?;
            if op == OpId(0)
                && let Some(c) = cache
            {
                c.put0(0, val);
            }
            Ok(val)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    let mock = MockActFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(spec),
        },
        evals: AtomicUsize::new(0),
    };
    let out = run_fast_bfs(
        &mock.inner.hir,
        &mock,
        &ctx,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    match out {
        CheckOutcome::Success(st) => assert_eq!(st.distinct_states, 10),
        other => panic!("expected 10-state Success, got {other:?}"),
    }
    assert_eq!(
        mock.evals.load(Ordering::Relaxed),
        10,
        "Action-level Memo0Dep::Op must NOT enable L2 cross-state memoization"
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements
)]
fn round7_sym_cache_transpose_l2_dep_filter_and_action_stutter_vars() {
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::eval::{
        compute_op_read_vars, compute_side_effect_ops, expr_action_stutter_dep_vars_mask,
    };
    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{
        CrossMemo0Table, CrossMemoArena, FastEvalCtx, FastSpecEvaluator, FastTransitionSink,
        Memo0Dep,
    };
    use crate::symmetry::{SymParentCache, SymmetryGroup};

    // Part 1: Memo0Dep precision filtering (1-var Expr hits L2; >3-var Op & top-level Invariant are masked out;
    // override on `called_ops` with >3 vars or side effect disables L2).
    let vars_5 = (0..5u16)
        .map(|i| VarDecl {
            id: VarId(i),
            name: format!("v{i}"),
            span: sp(1),
        })
        .collect::<Vec<_>>();
    let vref = |i: u16| HirExpr::StateVar {
        var: VarId(i),
        span: sp(1),
    };
    let op_one_var = OpId(0);
    let op_four_vars = OpId(1);
    let op_print_override = OpId(2);
    let op_inv_top = OpId(3);
    let op_helper_one_var = OpId(4);
    let op_init = OpId(5);
    let op_next = OpId(6);
    let spec_l2 = Arc::new(CompiledSpec {
        root_module: "Round7L2".to_owned(),
        module_names: vec!["Round7L2".to_owned()],
        strings: Vec::new(),
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        vars: vars_5,
        ops: vec![
            OpDef {
                id: op_one_var,
                name: "OneVarOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::SetEnum(vec![vref(0), HirExpr::Int(99)], sp(1))),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(1),
            },
            OpDef {
                id: op_four_vars,
                name: "FourVarOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Tuple(
                    vec![vref(0), vref(1), vref(2), vref(3)],
                    sp(1),
                )),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(1),
            },
            OpDef {
                id: op_print_override,
                name: "PrintOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Print,
                    args: vec![vref(0), vref(0)],
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: true,
                span: sp(1),
            },
            OpDef {
                id: op_inv_top,
                name: "InvTop".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vref(0)),
                    rhs: Box::new(vref(0)),
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(1),
            },
            OpDef {
                id: op_helper_one_var,
                name: "HelperOneVar".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(vref(0)),
                    rhs: Box::new(HirExpr::Int(10)),
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: true,
                span: sp(1),
            },
            OpDef {
                id: op_init,
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::And(
                    (0..5u16)
                        .map(|i| HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vref(i)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(2),
                        })
                        .collect(),
                    sp(2),
                )),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: op_next,
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vref(0)), sp(3))),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vref(1)), sp(3))),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(3),
                        },
                        HirExpr::Unchanged(
                            Box::new(HirExpr::Tuple(vec![vref(2), vref(3), vref(4)], sp(3))),
                            sp(3),
                        ),
                    ],
                    sp(3),
                )),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(op_init),
        default_next: Some(op_next),
        default_spec: None,
    });

    static CALLED_HELPER: [OpId; 1] = [OpId(4)];
    let slot_descriptors = [
        Memo0Dep::Expr {
            direct_vars: 1u128 << 2,
            called_ops: &CALLED_HELPER,
        }, // slot 0: reads v0 via HelperOneVar + v2 directly (2 vars -> eligible!)
        Memo0Dep::Op(op_four_vars), // slot 1: 4 vars -> NOT eligible
        Memo0Dep::Op(op_inv_top),   // slot 2: top-level invariant -> NOT eligible
        Memo0Dep::None,             // slot 3: None -> NOT eligible
    ];
    struct DepFilterFast {
        inner: HirFastBridge,
        slots: &'static [Memo0Dep],
        slot0_evals: AtomicUsize,
        slot2_evals: AtomicUsize,
    }
    impl FastSpecEvaluator for DepFilterFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            (4, 0, 0)
        }
        fn memo0_slot_deps(&self) -> &'static [Memo0Dep] {
            self.slots
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            // Probe slots 0 (eligible), 1 (>3 vars), 2 (top_inv) cleanly on each parent.
            if cache.get0(0).is_none() {
                self.slot0_evals.fetch_add(1, Ordering::Relaxed);
                cache.put0(0, AVal::int(77));
            }
            if cache.get0(1).is_none() {
                cache.put0(1, AVal::int(88));
            }
            if cache.get0(2).is_none() {
                self.slot2_evals.fetch_add(1, Ordering::Relaxed);
                cache.put0(2, AVal::bool_val(true));
            }
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }
    let leaks_slots: &'static [Memo0Dep] = Box::leak(Box::new(slot_descriptors));
    let mut table_direct =
        CrossMemo0Table::new(vec![(true, 0b101), (false, 0b1111), (false, 1), (false, 0)]);
    assert_eq!(table_direct.eligible_mask(), (0b0001u128, false));
    assert!(table_direct.has_enabled_slots());
    let l2_arena = CrossMemoArena::new();
    let mut sc_stor = crate::fast_ctx::StateCacheStorage::new(4, 0, 0);
    let b_tmp = Bump::new();
    {
        let fps = [10u128, 20, 30, 40, 50];
        let mut sc = unsafe { sc_stor.session_l2(&b_tmp, &mut table_direct, &l2_arena, &fps, 0) };
        sc.put0(0, AVal::int(555));
        sc.put0(1, AVal::int(666));
        let mut sc2 = unsafe { sc_stor.session_l2(&b_tmp, &mut table_direct, &l2_arena, &fps, 0) };
        assert!(sc2.get0(0).is_some_and(|v| v.bitwise_eq(AVal::int(555))));
        assert!(
            sc2.get0(1).is_none(),
            ">3-var slot must be skipped via l2_slot_mask"
        );
    }

    let cfg_inv_top = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["InvTop".to_owned()],
        ..CfgFile::default()
    };
    let ctx_normal = RuntimeContext::new(Arc::clone(&spec_l2), cfg_inv_top.clone(), [], 1).unwrap();
    let probe_normal = DepFilterFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_l2)),
        },
        slots: leaks_slots,
        slot0_evals: AtomicUsize::new(0),
        slot2_evals: AtomicUsize::new(0),
    };
    let out_normal = run_fast_bfs(
        &probe_normal.inner.hir,
        &probe_normal,
        &ctx_normal,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert!(matches!(out_normal, CheckOutcome::Success(ref s) if s.distinct_states == 2));
    // (0,0,0,0,0) -> (0,1,0,0,0): same (v0, v2) so slot 0 L2 hits on child -> only 1 evaluation!
    assert_eq!(probe_normal.slot0_evals.load(Ordering::Relaxed), 1);
    // Slot 2 (top_inv_ops) must NEVER be L2-cached across states even though it only reads v0.
    assert_eq!(
        probe_normal.slot2_evals.load(Ordering::Relaxed),
        2,
        "top_inv_ops slot 2 must bypass L2 caching and re-evaluate on child state"
    );

    // Negative mutation on Memo0Dep::Expr: override `HelperOneVar <- PrintOp` (side effect!) ->
    // L2 must be DISABLED cleanly so `slot0_evals` runs on BOTH distinct states!
    let mut cfg_ov_fx = cfg_inv_top.clone();
    cfg_ov_fx.constants.push(ConstBinding::Substitute {
        lhs: "HelperOneVar".to_owned(),
        rhs: "PrintOp".to_owned(),
        line: 1,
    });
    let ctx_ov_fx = RuntimeContext::new(Arc::clone(&spec_l2), cfg_ov_fx, [], 1).unwrap();
    let probe_ov_fx = DepFilterFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_l2)),
        },
        slots: leaks_slots,
        slot0_evals: AtomicUsize::new(0),
        slot2_evals: AtomicUsize::new(0),
    };
    let _ = run_fast_bfs(
        &probe_ov_fx.inner.hir,
        &probe_ov_fx,
        &ctx_ov_fx,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert_eq!(
        probe_ov_fx.slot0_evals.load(Ordering::Relaxed),
        2,
        "overriding called_op with side-effectful PrintOp must disable L2 slot"
    );

    // Negative mutation on >3-var override: `HelperOneVar <- FourVarOp` (v0..v3 -> total {v0,v1,v2,v3} = 4 vars) -> disables L2!
    let mut cfg_ov_4 = cfg_inv_top;
    cfg_ov_4.constants.push(ConstBinding::Substitute {
        lhs: "HelperOneVar".to_owned(),
        rhs: "FourVarOp".to_owned(),
        line: 1,
    });
    let ctx_ov_4 = RuntimeContext::new(Arc::clone(&spec_l2), cfg_ov_4, [], 1).unwrap();
    let probe_ov_4 = DepFilterFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_l2)),
        },
        slots: leaks_slots,
        slot0_evals: AtomicUsize::new(0),
        slot2_evals: AtomicUsize::new(0),
    };
    let _ = run_fast_bfs(
        &probe_ov_4.inner.hir,
        &probe_ov_4,
        &ctx_ov_4,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert_eq!(
        probe_ov_4.slot0_evals.load(Ordering::Relaxed),
        2,
        "overriding called_op to read 4 vars total must exceed <= 3-var L2 filter"
    );

    // Part 2: Transposed bitmask SymParentCache + multi-perm TAG_DENSE_ATOM_FUNC parity (`n_vars = 5, 20, 66`, `n_perms = 6, 24`).
    let shapes = ShapeTable::empty();
    for (num_sym_atoms, expected_perms) in [(3usize, 6usize), (4usize, 24usize)] {
        let mut bijections = Vec::new();
        let atoms: Vec<AtomId> = (0..num_sym_atoms)
            .map(|i| AtomId(u16::try_from(i).unwrap()))
            .collect();
        // Generate full S_3 (6) or S_4 (24) by simple heap's algorithm via all permutations.
        fn gen_perms(k: usize, a: &mut [AtomId], out: &mut Vec<Value>) {
            if k == 1 {
                let entries: Vec<(Value, Value)> = a
                    .iter()
                    .enumerate()
                    .map(|(idx, &mapped)| {
                        (
                            Value::Atom(AtomId(u16::try_from(idx).unwrap())),
                            Value::Atom(mapped),
                        )
                    })
                    .collect();
                out.push(Value::make_func(entries, Span::default()).unwrap());
                return;
            }
            gen_perms(k - 1, a, out);
            for i in 0..k - 1 {
                if k.is_multiple_of(2) {
                    a.swap(i, k - 1);
                } else {
                    a.swap(0, k - 1);
                }
                gen_perms(k - 1, a, out);
            }
        }
        let mut tmp_atoms = atoms;
        gen_perms(num_sym_atoms, &mut tmp_atoms, &mut bijections);
        let sym_group = SymmetryGroup::from_tla_set(
            &Value::make_set(bijections, sp(1)).unwrap(),
            num_sym_atoms,
            sp(1),
        )
        .unwrap();
        assert_eq!(sym_group.perms().len(), expected_perms);

        let a0 = AtomId(0);
        let a1 = AtomId(1);
        let a2 = AtomId(2);
        for n_vars in [5usize, 20usize, 66usize] {
            let dense_parent = Value::make_func(
                (0..num_sym_atoms)
                    .map(|i| {
                        let aid = AtomId(u16::try_from(i).unwrap());
                        let v = if i.is_multiple_of(2) {
                            Value::Seq(
                                vec![Value::Int(i64::try_from(i).unwrap()), Value::Int(1)].into(),
                            )
                        } else {
                            Value::Atom(AtomId(u16::try_from((i + 1) % num_sym_atoms).unwrap()))
                        };
                        (Value::Atom(aid), v)
                    })
                    .collect(),
                sp(1),
            )
            .unwrap();
            let mut vals: Vec<Value> = vec![Value::Atom(a1), Value::Int(7), dense_parent.clone()];
            while vals.len() < n_vars {
                vals.push(Value::Atom(if vals.len().is_multiple_of(2) {
                    a2
                } else {
                    a0
                }));
            }
            let b_sym = Bump::new();
            let p_avals: Vec<AVal<'_>> = vals
                .iter()
                .map(|v| AVal::from_value(v, &shapes, &b_sym).unwrap())
                .collect();
            let mut p_fps = vec![0u128; n_vars];
            let (p_fp, win_p) = sym_group
                .canonical_fp128_aval_incremental(
                    &p_avals,
                    None,
                    u128::MAX,
                    &shapes,
                    None,
                    &mut p_fps,
                )
                .unwrap();
            assert_eq!(
                p_fp,
                sym_group.canonical_fp128_aval(&p_avals, &shapes).unwrap(),
                "n_vars={n_vars} n_perms={expected_perms}"
            );
            for perm_probe in [
                &sym_group.perms()[1],
                &sym_group.perms()[sym_group.perms().len() - 1],
            ] {
                let perm_vals: Vec<Value> = vals.iter().map(|v| v.permute(perm_probe)).collect();
                let perm_avals: Vec<AVal<'_>> = perm_vals
                    .iter()
                    .map(|v| AVal::from_value(v, &shapes, &b_sym).unwrap())
                    .collect();
                assert_eq!(
                    sym_group
                        .canonical_fp128_aval(&perm_avals, &shapes)
                        .unwrap(),
                    p_fp,
                    "orbit invariance failed for n_vars={n_vars}"
                );
            }

            // Change only var 2 (dense_atom_func) so parent vars stay cached via transposed SymParentCache.
            let mut child_vals = vals;
            child_vals[2] = Value::make_func(
                (0..num_sym_atoms)
                    .map(|i| {
                        let aid = AtomId(u16::try_from(i).unwrap());
                        let v = if i == 0 {
                            Value::Atom(a2)
                        } else {
                            Value::Seq(
                                vec![Value::Int(42), Value::Int(i64::try_from(i).unwrap())].into(),
                            )
                        };
                        (Value::Atom(aid), v)
                    })
                    .collect(),
                sp(1),
            )
            .unwrap();
            let c_avals: Vec<AVal<'_>> = child_vals
                .iter()
                .map(|v| AVal::from_value(v, &shapes, &b_sym).unwrap())
                .collect();
            let mut cache_t = SymParentCache::new();
            cache_t.begin_parent(expected_perms, n_vars, Some(win_p), Some(&p_fps));
            let mut c_fps = vec![0u128; n_vars];
            let (c_fp, _) = sym_group
                .canonical_fp128_aval_incremental(
                    &c_avals,
                    Some(&p_avals),
                    1u128 << 2,
                    &shapes,
                    Some(&mut cache_t),
                    &mut c_fps,
                )
                .unwrap();
            assert_eq!(
                c_fp,
                sym_group.canonical_fp128_aval(&c_avals, &shapes).unwrap(),
                "child mismatch n_vars={n_vars} n_perms={expected_perms}"
            );
            let perm_child: Vec<Value> = child_vals
                .iter()
                .map(|v| v.permute(&sym_group.perms()[expected_perms / 2]))
                .collect();
            let perm_child_avals: Vec<AVal<'_>> = perm_child
                .iter()
                .map(|v| AVal::from_value(v, &shapes, &b_sym).unwrap())
                .collect();
            assert_eq!(
                sym_group
                    .canonical_fp128_aval(&perm_child_avals, &shapes)
                    .unwrap(),
                c_fp,
                "child orbit invariance failed n_vars={n_vars}"
            );
        }
    }

    // Part 3: expr_action_stutter_dep_vars_mask + child_bits propagation (Storage NamesAreNotReused pattern).
    let f_linked = StrId(0);
    let s_up = StrId(1);
    let s_ok = StrId(2);
    let v_status = VarId(0);
    let v_sc = VarId(1);
    let v_sd = VarId(2);
    let v_bc = VarId(3);
    let v_bd = VarId(4);
    let loc_id = LocalId(0);
    let loc_b = LocalId(1);
    let make_action_prop_expr = |diff_rhs_var: VarId| {
        HirExpr::Implies(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: v_status,
                        span: sp(10),
                    }),
                    sp(10),
                )),
                rhs: Box::new(HirExpr::Str(s_up)),
                span: sp(10),
            }),
            Box::new(HirExpr::And(
                vec![
                    HirExpr::Forall {
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(loc_id),
                            set: Box::new(HirExpr::BinOp {
                                op: BinOp::SetDiff,
                                lhs: Box::new(HirExpr::Domain(
                                    Box::new(HirExpr::Prime(
                                        Box::new(HirExpr::StateVar {
                                            var: v_sc,
                                            span: sp(11),
                                        }),
                                        sp(11),
                                    )),
                                    sp(11),
                                )),
                                rhs: Box::new(HirExpr::Domain(
                                    Box::new(HirExpr::StateVar {
                                        var: diff_rhs_var,
                                        span: sp(11),
                                    }),
                                    sp(11),
                                )),
                                span: sp(11),
                            }),
                            span: sp(11),
                        }],
                        body: Box::new(HirExpr::Not(
                            Box::new(HirExpr::FieldAccess {
                                record: Box::new(HirExpr::FuncApp {
                                    func: Box::new(HirExpr::StateVar {
                                        var: v_sd,
                                        span: sp(11),
                                    }),
                                    args: vec![HirExpr::LocalVar {
                                        local: loc_id,
                                        span: sp(11),
                                    }],
                                    span: sp(11),
                                }),
                                field: f_linked,
                                span: sp(11),
                            }),
                            sp(11),
                        )),
                        span: sp(11),
                    },
                    HirExpr::Forall {
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(loc_b),
                            set: Box::new(HirExpr::Domain(
                                Box::new(HirExpr::Prime(
                                    Box::new(HirExpr::StateVar {
                                        var: v_bc,
                                        span: sp(12),
                                    }),
                                    sp(12),
                                )),
                                sp(12),
                            )),
                            span: sp(12),
                        }],
                        body: Box::new(HirExpr::Implies(
                            Box::new(HirExpr::And(
                                vec![
                                    HirExpr::BinOp {
                                        op: BinOp::Eq,
                                        lhs: Box::new(HirExpr::FuncApp {
                                            func: Box::new(HirExpr::Prime(
                                                Box::new(HirExpr::StateVar {
                                                    var: v_bc,
                                                    span: sp(12),
                                                }),
                                                sp(12),
                                            )),
                                            args: vec![HirExpr::LocalVar {
                                                local: loc_b,
                                                span: sp(12),
                                            }],
                                            span: sp(12),
                                        }),
                                        rhs: Box::new(HirExpr::Str(s_ok)),
                                        span: sp(12),
                                    },
                                    HirExpr::Or(
                                        vec![
                                            HirExpr::BinOp {
                                                op: BinOp::NotIn,
                                                lhs: Box::new(HirExpr::LocalVar {
                                                    local: loc_b,
                                                    span: sp(12),
                                                }),
                                                rhs: Box::new(HirExpr::Domain(
                                                    Box::new(HirExpr::StateVar {
                                                        var: v_bc,
                                                        span: sp(12),
                                                    }),
                                                    sp(12),
                                                )),
                                                span: sp(12),
                                            },
                                            HirExpr::BinOp {
                                                op: BinOp::Neq,
                                                lhs: Box::new(HirExpr::FuncApp {
                                                    func: Box::new(HirExpr::StateVar {
                                                        var: v_bc,
                                                        span: sp(12),
                                                    }),
                                                    args: vec![HirExpr::LocalVar {
                                                        local: loc_b,
                                                        span: sp(12),
                                                    }],
                                                    span: sp(12),
                                                }),
                                                rhs: Box::new(HirExpr::Str(s_ok)),
                                                span: sp(12),
                                            },
                                        ],
                                        sp(12),
                                    ),
                                ],
                                sp(12),
                            )),
                            Box::new(HirExpr::BinOp {
                                op: BinOp::NotIn,
                                lhs: Box::new(HirExpr::LocalVar {
                                    local: loc_b,
                                    span: sp(13),
                                }),
                                rhs: Box::new(HirExpr::Domain(
                                    Box::new(HirExpr::StateVar {
                                        var: v_bd,
                                        span: sp(13),
                                    }),
                                    sp(13),
                                )),
                                span: sp(13),
                            }),
                            sp(13),
                        )),
                        span: sp(13),
                    },
                ],
                sp(13),
            )),
            sp(13),
        )
    };

    let prop_clean = make_action_prop_expr(v_sc);
    let prop_mutated = make_action_prop_expr(v_sd);
    let mk_spec = |prop_expr: HirExpr, next_expr: HirExpr| {
        Arc::new(CompiledSpec {
            root_module: "StutterDepTest".to_owned(),
            module_names: vec!["StutterDepTest".to_owned()],
            strings: vec!["linked".to_owned(), "up".to_owned(), "ok".to_owned()],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            vars: vec![
                VarDecl {
                    id: v_status,
                    name: "status".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: v_sc,
                    name: "segsC".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: v_sd,
                    name: "segsD".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: v_bc,
                    name: "basesC".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: v_bd,
                    name: "basesD".to_owned(),
                    span: sp(1),
                },
            ],
            ops: vec![
                OpDef {
                    id: OpId(0),
                    name: "Init".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    body: OpBody::Expr(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_status,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::Str(s_up)),
                                span: sp(1),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_sc,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::FuncCtor {
                                    binders: vec![Binder {
                                        pattern: BinderPattern::Single(LocalId(10)),
                                        set: Box::new(HirExpr::SetEnum(
                                            vec![HirExpr::Int(1)],
                                            sp(1),
                                        )),
                                        span: sp(1),
                                    }],
                                    body: Box::new(HirExpr::Str(s_ok)),
                                    span: sp(1),
                                }),
                                span: sp(1),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_sd,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::StateVar {
                                    var: v_sc,
                                    span: sp(1),
                                }),
                                span: sp(1),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_bc,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::StateVar {
                                    var: v_sc,
                                    span: sp(1),
                                }),
                                span: sp(1),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_bd,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::StateVar {
                                    var: v_sc,
                                    span: sp(1),
                                }),
                                span: sp(1),
                            },
                        ],
                        sp(1),
                    )),
                    level: OpLevel::State,
                    is_recursive: false,
                    overridable: false,
                    span: sp(1),
                },
                OpDef {
                    id: OpId(1),
                    name: "Next".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    body: OpBody::Expr(next_expr),
                    level: OpLevel::Action,
                    is_recursive: false,
                    overridable: false,
                    span: sp(2),
                },
                OpDef {
                    id: OpId(2),
                    name: "Prop".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    body: OpBody::Expr(HirExpr::BoxAction {
                        action: Box::new(prop_expr),
                        vars: Box::new(HirExpr::Tuple(
                            vec![
                                HirExpr::StateVar {
                                    var: v_status,
                                    span: sp(3),
                                },
                                HirExpr::StateVar {
                                    var: v_sc,
                                    span: sp(3),
                                },
                                HirExpr::StateVar {
                                    var: v_sd,
                                    span: sp(3),
                                },
                                HirExpr::StateVar {
                                    var: v_bc,
                                    span: sp(3),
                                },
                                HirExpr::StateVar {
                                    var: v_bd,
                                    span: sp(3),
                                },
                            ],
                            sp(3),
                        )),
                        span: sp(3),
                    }),
                    level: OpLevel::Temporal,
                    is_recursive: false,
                    overridable: false,
                    span: sp(3),
                },
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: Some(OpId(0)),
            default_next: Some(OpId(1)),
            default_spec: None,
        })
    };

    let next_two_hops = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: v_sd,
                        span: sp(2),
                    }),
                    sp(2),
                )),
                rhs: Box::new(HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::StateVar {
                            var: v_sd,
                            span: sp(2),
                        }),
                        rhs: Box::new(HirExpr::Int(99)),
                        span: sp(2),
                    }),
                    then_br: Box::new(HirExpr::Int(98)),
                    else_br: Box::new(HirExpr::Int(99)),
                    span: sp(2),
                }), // 0 -> 99 -> 98 -> 99 across BFS levels changing only segsD!
                span: sp(2),
            },
            HirExpr::Unchanged(
                Box::new(HirExpr::Tuple(
                    vec![
                        HirExpr::StateVar {
                            var: v_status,
                            span: sp(2),
                        },
                        HirExpr::StateVar {
                            var: v_sc,
                            span: sp(2),
                        },
                        HirExpr::StateVar {
                            var: v_bc,
                            span: sp(2),
                        },
                        HirExpr::StateVar {
                            var: v_bd,
                            span: sp(2),
                        },
                    ],
                    sp(2),
                )),
                sp(2),
            ),
        ],
        sp(2),
    );
    let spec_clean = mk_spec(prop_clean.clone(), next_two_hops.clone());
    let overrides: Vec<OpId> = (0..spec_clean.ops.len())
        .map(|i| OpId(u16::try_from(i).unwrap()))
        .collect();
    let fx = compute_side_effect_ops(&spec_clean, &overrides);
    let op_all = compute_op_read_vars(&spec_clean, &overrides, &fx);
    let (u_clean, mask_clean) =
        expr_action_stutter_dep_vars_mask(&spec_clean, &overrides, &fx, &op_all, &prop_clean);
    assert!(!u_clean);
    let expected_clean = (1u128 << 0) | (1u128 << 1) | (1u128 << 3); // status, segsC, basesC ONLY!
    assert_eq!(mask_clean, expected_clean);

    struct ActionProbeFast {
        inner: HirFastBridge,
        action_evals: std::sync::atomic::AtomicUsize,
    }
    impl FastSpecEvaluator for ActionProbeFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            self.inner.memo_counts()
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            self.inner
                .generate_next_fast(ctx, bump, cache, next_op, cur, emit)
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            if next.is_some() && !in_prime {
                self.action_evals
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    // Changing only `segsD` must propagate `child_bits` so prop is evaluated ONCE (root only).
    let cfg_prop = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["Prop".to_owned()],
        ..CfgFile::default()
    };
    let ctx_clean = RuntimeContext::new(Arc::clone(&spec_clean), cfg_prop.clone(), [], 1).unwrap();
    let probe_clean = ActionProbeFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(Arc::clone(&spec_clean)),
        },
        action_evals: std::sync::atomic::AtomicUsize::new(0),
    };
    let out_clean = run_fast_bfs(
        &probe_clean.inner.hir,
        &probe_clean,
        &ctx_clean,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert!(matches!(out_clean, CheckOutcome::Success(ref s) if s.distinct_states == 3));
    assert_eq!(
        probe_clean
            .action_evals
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "child_bits propagation must skip re-evaluating Prop on level-1 & level-2 children"
    );

    // Negative mutation 1: `DOMAIN segsC' \ DOMAIN segsD` MUST keep `segsD` (bit 2) and re-evaluate children.
    let (u_mut, mask_mut) =
        expr_action_stutter_dep_vars_mask(&spec_clean, &overrides, &fx, &op_all, &prop_mutated);
    assert!(!u_mut);
    assert_ne!(mask_mut & (1u128 << 2), 0, "mutated diff must retain segsD");
    let spec_mut = mk_spec(prop_mutated, next_two_hops);
    let ctx_mut = RuntimeContext::new(Arc::clone(&spec_mut), cfg_prop.clone(), [], 1).unwrap();
    let probe_mut = ActionProbeFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(spec_mut),
        },
        action_evals: std::sync::atomic::AtomicUsize::new(0),
    };
    let out_mut = run_fast_bfs(
        &probe_mut.inner.hir,
        &probe_mut,
        &ctx_mut,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert!(
        matches!(
            out_mut,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 77, .. }, _)
        ),
        "mutated Prop depending on segsD must re-evaluate at state (sd=99) and hit DOMAIN error: {out_mut:?}"
    );
    assert!(
        probe_mut
            .action_evals
            .load(std::sync::atomic::Ordering::Relaxed)
            >= 2,
        "mutated Prop depending on segsD must NOT skip child re-evaluation"
    );

    // Negative mutation 2: changing `segsC` to an ill-typed integer MUST still trigger exit 77 TypeError
    // because `segsC` IS in `action_stutter_vars` (domain of non-function triggers error on stutter/step).
    let spec_bad_segsc = mk_spec(
        prop_clean,
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_sc,
                            span: sp(2),
                        }),
                        sp(2),
                    )),
                    rhs: Box::new(HirExpr::Int(42)), // ill-typed non-function!
                    span: sp(2),
                },
                HirExpr::Unchanged(
                    Box::new(HirExpr::Tuple(
                        vec![
                            HirExpr::StateVar {
                                var: v_status,
                                span: sp(2),
                            },
                            HirExpr::StateVar {
                                var: v_sd,
                                span: sp(2),
                            },
                            HirExpr::StateVar {
                                var: v_bc,
                                span: sp(2),
                            },
                            HirExpr::StateVar {
                                var: v_bd,
                                span: sp(2),
                            },
                        ],
                        sp(2),
                    )),
                    sp(2),
                ),
            ],
            sp(2),
        ),
    );
    let ctx_bad = RuntimeContext::new(Arc::clone(&spec_bad_segsc), cfg_prop, [], 1).unwrap();
    let bridge_bad = HirFastBridge {
        hir: HirEvaluator::new(spec_bad_segsc),
    };
    let out_bad = run_fast_bfs(
        &bridge_bad.hir,
        &bridge_bad,
        &ctx_bad,
        &RunConfig {
            check_deadlock: false,
            workers: 1,
            ..default_run_cfg(RunMode::Check)
        },
    );
    assert!(
        matches!(
            out_bad,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 77, .. }, _)
        ),
        "changing segsC to non-function must still raise exit 77 TypeError: got {out_bad:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package2_action_prop_errors_opref_const_symmetry_and_epoch_fixes() {
    use crate::eval::{compute_op_read_vars, compute_side_effect_ops};
    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{
        CrossMemo0Table, CrossMemoArena, FastBackedSpecEvaluator, FastEvalCtx, StateCacheStorage,
    };
    use crate::symmetry::{SymParentCache, SymmetryGroup};
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable};

    // 1. ActionProp error (1 \div 0 -> exit 75) & non-bool (42 -> exit 77) & side effect (Assert -> exit 14)
    //    must NEVER be swallowed when `(vars_mask & changed_vars) == 0`, plus multi-binder diff in stutter_dep_vars.
    let v_x = VarId(0);
    let v_y = VarId(1);
    let make_action_err_spec = |prop_body: HirExpr| {
        Arc::new(CompiledSpec {
            root_module: "ActErrSpec".to_owned(),
            module_names: vec!["ActErrSpec".to_owned()],
            strings: vec!["boom".to_owned()],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            vars: vec![
                VarDecl {
                    id: v_x,
                    name: "x".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: v_y,
                    name: "y".to_owned(),
                    span: sp(1),
                },
            ],
            ops: vec![
                OpDef {
                    id: OpId(0),
                    name: "Init".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    body: OpBody::Expr(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_x,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::Int(0)),
                                span: sp(1),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::StateVar {
                                    var: v_y,
                                    span: sp(1),
                                }),
                                rhs: Box::new(HirExpr::Int(0)),
                                span: sp(1),
                            },
                        ],
                        sp(1),
                    )),
                    level: OpLevel::State,
                    is_recursive: false,
                    overridable: false,
                    span: sp(1),
                },
                OpDef {
                    id: OpId(1),
                    name: "Next".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    // Only y changes; x stays unchanged, so `(vars_mask & changed_vars) == 0` when vars == <<x>>.
                    body: OpBody::Expr(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(
                                    Box::new(HirExpr::StateVar {
                                        var: v_y,
                                        span: sp(2),
                                    }),
                                    sp(2),
                                )),
                                rhs: Box::new(HirExpr::BinOp {
                                    op: BinOp::Add,
                                    lhs: Box::new(HirExpr::StateVar {
                                        var: v_y,
                                        span: sp(2),
                                    }),
                                    rhs: Box::new(HirExpr::Int(1)),
                                    span: sp(2),
                                }),
                                span: sp(2),
                            },
                            HirExpr::Unchanged(
                                Box::new(HirExpr::StateVar {
                                    var: v_x,
                                    span: sp(2),
                                }),
                                sp(2),
                            ),
                        ],
                        sp(2),
                    )),
                    level: OpLevel::Action,
                    is_recursive: false,
                    overridable: false,
                    span: sp(2),
                },
                OpDef {
                    id: OpId(2),
                    name: "Prop".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    body: OpBody::Expr(HirExpr::BoxAction {
                        action: Box::new(prop_body),
                        vars: Box::new(HirExpr::StateVar {
                            var: v_x,
                            span: sp(3),
                        }),
                        span: sp(3),
                    }),
                    level: OpLevel::Temporal,
                    is_recursive: false,
                    overridable: false,
                    span: sp(3),
                },
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: Some(OpId(0)),
            default_next: Some(OpId(1)),
            default_spec: None,
        })
    };
    let cfg_prop = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["Prop".to_owned()],
        ..CfgFile::default()
    };

    // 1a: Division by zero in BoxAction over `<<x>>` when only `y` changes -> exit 75.
    let div_zero = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::BinOp {
            op: BinOp::IntDiv,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(3),
        }),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(3),
    };
    let spec_div = make_action_err_spec(div_zero);
    let ctx_div = RuntimeContext::new(Arc::clone(&spec_div), cfg_prop.clone(), [], 1).unwrap();
    let bridge_div = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec_div)),
    };
    let out_div = run_fast_bfs(
        &bridge_div.hir,
        &bridge_div,
        &ctx_div,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(
            out_div,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 77, ref message, .. }, _)
                if message.contains("division by zero")
        ),
        "1 \\div 0 inside action property must surface exit 77 even when vars_mask & changed_vars == 0: {out_div:?}"
    );

    // 1b: Non-boolean integer 42 in BoxAction over `<<x>>` when only `y` changes -> exit 77 TypeError.
    let spec_nonbool = make_action_err_spec(HirExpr::Int(42));
    let ctx_nb = RuntimeContext::new(Arc::clone(&spec_nonbool), cfg_prop.clone(), [], 1).unwrap();
    let bridge_nb = HirFastBridge {
        hir: HirEvaluator::new(spec_nonbool),
    };
    let out_nb = run_fast_bfs(
        &bridge_nb.hir,
        &bridge_nb,
        &ctx_nb,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(
            out_nb,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 77, .. }, _)
        ),
        "non-boolean action property must raise exit 77 even when vars_mask & changed_vars == 0: {out_nb:?}"
    );

    // 1c: Assert side effect in BoxAction over `<<x>>` when only `y` changes -> exit 14 AssertFailed.
    let assert_boom = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp(3),
    };
    let spec_assert = make_action_err_spec(assert_boom);
    let ctx_as = RuntimeContext::new(Arc::clone(&spec_assert), cfg_prop, [], 1).unwrap();
    let bridge_as = HirFastBridge {
        hir: HirEvaluator::new(spec_assert),
    };
    let out_as = run_fast_bfs(
        &bridge_as.hir,
        &bridge_as,
        &ctx_as,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(
            out_as,
            CheckOutcome::Violated(eistla_ir::Violation::AssertFailure { exit_code: 14, .. }, _)
        ),
        "Assert side effect inside action property must raise exit 14: {out_as:?}"
    );

    // 1d: Multi-binder quantifier `\E a \in (DOMAIN x' \ DOMAIN x), b \in y' : TRUE` MUST retain y in stutter mask.
    let multi_binder = HirExpr::Exists {
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::SetDiff,
                    lhs: Box::new(HirExpr::Domain(
                        Box::new(HirExpr::Prime(
                            Box::new(HirExpr::StateVar {
                                var: v_x,
                                span: sp(1),
                            }),
                            sp(1),
                        )),
                        sp(1),
                    )),
                    rhs: Box::new(HirExpr::Domain(
                        Box::new(HirExpr::StateVar {
                            var: v_x,
                            span: sp(1),
                        }),
                        sp(1),
                    )),
                    span: sp(1),
                }),
                span: sp(1),
            },
            Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: v_y,
                        span: sp(1),
                    }),
                    sp(1),
                )),
                span: sp(1),
            },
        ],
        body: Box::new(HirExpr::Bool(true)),
        span: sp(1),
    };
    let ov_id = vec![OpId(0), OpId(1), OpId(2)];
    let fx_id = vec![false; 3];
    let op_reads = vec![(false, 0u128); 3];
    let (mb_u, mb_mask) = crate::eval::expr_action_stutter_dep_vars_mask(
        &spec_div,
        &ov_id,
        &fx_id,
        &op_reads,
        &multi_binder,
    );
    assert!(!mb_u);
    assert_ne!(
        mb_mask & (1u128 << 1),
        0,
        "multi-binder must keep second binder's v_y bit"
    );

    // 2. HirExpr::OpRef and HirExpr::Const overrides propagate levels, side effects, and read_vars.
    let spec_ref = Arc::new(CompiledSpec {
        root_module: "RefSpec".to_owned(),
        module_names: vec!["RefSpec".to_owned()],
        strings: vec!["hi".to_owned()],
        constants: vec![ConstDecl {
            id: ConstId(0),
            op_id: OpId(0),
            name: "C".to_owned(),
            span: sp(1),
        }],
        declared_atoms: Vec::new(),
        vars: vec![VarDecl {
            id: v_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "C".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Constant(ConstId(0)),
                level: OpLevel::Constant,
                is_recursive: false,
                overridable: true,
                span: sp(1),
            },
            OpDef {
                id: OpId(1),
                name: "StateOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::StateVar {
                    var: v_x,
                    span: sp(2),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(2),
                name: "ActionPred".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: LocalId(0),
                    name: "u".to_owned(),
                    arity: 0,
                }],
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_x,
                            span: sp(3),
                        }),
                        sp(3),
                    )),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            OpDef {
                id: OpId(3),
                name: "PrintOp".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::PrintT,
                    args: vec![HirExpr::Str(StrId(0))],
                    span: sp(4),
                }),
                level: OpLevel::Constant,
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
            OpDef {
                id: OpId(4),
                name: "UseRef".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Tuple(
                    vec![
                        HirExpr::Const {
                            op: OpId(0),
                            cid: ConstId(0),
                            span: sp(5),
                        },
                        HirExpr::OpRef {
                            op: OpId(2),
                            span: sp(5),
                        },
                    ],
                    sp(5),
                )),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                span: sp(5),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let synthetic_overrides = [OpId(1), OpId(1), OpId(2), OpId(3), OpId(4)];
    let no_fx = vec![false; 5];
    let reads_ref = compute_op_read_vars(&spec_ref, &synthetic_overrides, &no_fx);
    assert_ne!(
        reads_ref[4].1 & 1,
        0,
        "Const/OpRef inside UseRef must carry v_x read mask when C -> StateOp"
    );
    let const_node = HirExpr::Const {
        op: OpId(0),
        cid: ConstId(0),
        span: sp(5),
    };
    let (_, const_mask) =
        crate::eval::expr_read_vars_mask(&synthetic_overrides, &no_fx, &reads_ref, 1, &const_node);
    assert_ne!(
        const_mask & 1,
        0,
        "HirExpr::Const must resolve through overrides in expr_read_vars_mask_inner"
    );
    let (all_opref, primed_opref) = crate::eval::expr_action_primed_vars_mask(
        &synthetic_overrides,
        &no_fx,
        &reads_ref,
        &reads_ref,
        1,
        &HirExpr::OpRef {
            op: OpId(2),
            span: sp(5),
        },
    );
    let _ = all_opref;
    assert_ne!(
        primed_opref & 1,
        0,
        "HirExpr::OpRef to ActionPred must report v_x in primed/all mask"
    );

    let cfg_print_ov = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "C".to_owned(),
            rhs: "PrintOp".to_owned(),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let ctx_print = RuntimeContext::new(Arc::clone(&spec_ref), cfg_print_ov, [], 1).unwrap();
    let fx_print = compute_side_effect_ops(&spec_ref, ctx_print.op_overrides());
    assert!(
        fx_print[0] && fx_print[4],
        "overriding Const with PrintOp must mark Const and caller side-effectful"
    );
    assert_eq!(ctx_print.eff_levels()[4], OpLevel::Action);

    // 3. Symmetry canonicalization on finite LazySet (SUBSET {a0} vs {{}, {a0}}) + incremental across a0<->a1.
    let shapes = ShapeTable::empty();
    let bump = Bump::new();
    let perm_id = Value::AtomFunc(Arc::from([
        (AtomId(0), Value::Atom(AtomId(0))),
        (AtomId(1), Value::Atom(AtomId(1))),
    ]));
    let perm_swap = Value::AtomFunc(Arc::from([
        (AtomId(0), Value::Atom(AtomId(1))),
        (AtomId(1), Value::Atom(AtomId(0))),
    ]));
    let sym = SymmetryGroup::from_tla_set(
        &Value::make_set(vec![perm_id, perm_swap], sp(1)).unwrap(),
        2,
        sp(1),
    )
    .unwrap();
    let lazy_sub0 = AVal::from_value(
        &Value::LazySet(Arc::new(eistla_ir::LazySet::Subset(
            Value::make_set(vec![Value::Atom(AtomId(0))], sp(1)).unwrap(),
        ))),
        &shapes,
        &bump,
    )
    .unwrap();
    let lazy_sub1 = AVal::from_value(
        &Value::LazySet(Arc::new(eistla_ir::LazySet::Subset(
            Value::make_set(vec![Value::Atom(AtomId(1))], sp(1)).unwrap(),
        ))),
        &shapes,
        &bump,
    )
    .unwrap();
    let exp_sub0 = AVal::from_value(
        &Value::make_set(
            vec![
                Value::empty_set(),
                Value::make_set(vec![Value::Atom(AtomId(0))], sp(1)).unwrap(),
            ],
            sp(1),
        )
        .unwrap(),
        &shapes,
        &bump,
    )
    .unwrap();
    assert_eq!(
        sym.canonical_fp128_aval(&[lazy_sub0], &shapes).unwrap(),
        sym.canonical_fp128_aval(&[exp_sub0], &shapes).unwrap(),
        "SUBSET {{a0}} must canonicalize identically to explicit {{{{}}, {{a0}}}}"
    );
    assert_eq!(
        sym.canonical_fp128_aval(&[lazy_sub0], &shapes).unwrap(),
        sym.canonical_fp128_aval(&[lazy_sub1], &shapes).unwrap(),
        "symmetric SUBSET {{a0}} and SUBSET {{a1}} must collide in canonical orbit"
    );

    // 4. u32::MAX epoch wraparound on CrossMemoArena, StateCacheStorage, and SymParentCache.
    let mut arena = CrossMemoArena::new();
    arena.set_epoch_for_test(u32::MAX);
    let _fill = arena.bump().alloc_mut_slice_fill(20_000, 1u64);
    assert!(
        arena.maybe_reset(1024),
        "u32::MAX -> 1 wrap must signal true"
    );
    assert_eq!(arena.epoch(), 1);

    let mut sc_stor = StateCacheStorage::new(1, 0, 0);
    {
        let mut sc = sc_stor.session(&bump);
        sc.put0(0, AVal::int(77));
        assert!(sc.get0(0).is_some());
    }
    sc_stor.set_epoch_for_test(u32::MAX);
    {
        let mut sc = sc_stor.session(&bump);
        assert!(
            sc.get0(0).is_none(),
            "StateCacheStorage u32::MAX wraparound must clear stale epoch=1 entry"
        );
    }

    let mut sp_cache = SymParentCache::new();
    sp_cache.begin_parent(70, 2, Some(69), Some(&[100u128, 200u128]));
    sp_cache.set_wide_epoch_for_test(u32::MAX);
    sp_cache.begin_parent(65, 1, None, None);
    sp_cache.begin_parent(70, 2, None, None);
    assert!(
        sp_cache.get_for_test(69, 1).is_none(),
        "SymParentCache wide wrap must clear ALL entries"
    );

    // 4b: CrossMemo0 u32 perm_id >= 65536 must NOT collide with `(perm_id & 0xFFFF)` (`70_000 != 4464`).
    let mut l2_table = CrossMemo0Table::new(vec![(true, 0b1)]);
    let l2_arena = CrossMemoArena::new();
    let l2_fps = [999u128];
    {
        let mut sc_hi =
            unsafe { sc_stor.session_l2(&bump, &mut l2_table, &l2_arena, &l2_fps, 70_000) };
        sc_hi.put0(0, AVal::int(1234));
    }
    {
        let mut sc_hi_hit =
            unsafe { sc_stor.session_l2(&bump, &mut l2_table, &l2_arena, &l2_fps, 70_000) };
        assert!(
            sc_hi_hit
                .get0(0)
                .is_some_and(|v| v.bitwise_eq(AVal::int(1234)))
        );
    }
    {
        let mut sc_lo_miss = unsafe {
            sc_stor.session_l2(&bump, &mut l2_table, &l2_arena, &l2_fps, 0x1_1170 & 0xFFFF)
        };
        assert!(
            sc_lo_miss.get0(0).is_none(),
            "u32 perm_id 70000 must not truncate to 4464 and collide"
        );
    }
    // Switching a CrossMemo0Table to a brand-new CrossMemoArena (which also starts at epoch 1)
    // MUST clear stale entries so dangling pointers from the previous arena can never be read.
    let l2_arena_2 = CrossMemoArena::new();
    assert_eq!(l2_arena_2.epoch(), 1);
    {
        let mut sc_new_arena =
            unsafe { sc_stor.session_l2(&bump, &mut l2_table, &l2_arena_2, &l2_fps, 70_000) };
        assert!(
            sc_new_arena.get0(0).is_none(),
            "switching CrossMemo0Table to a new CrossMemoArena must invalidate old epoch=1 entries"
        );
    }

    // 4c: FastBackedSpecEvaluator::with_workspace caches small arenas and drops >8 MiB arenas.
    let pool_bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec_ref)),
    };
    let pool_fctx = FastEvalCtx::new(&ctx_print, &[]).unwrap();
    let pool_eval = FastBackedSpecEvaluator::new(Arc::clone(&spec_ref), &pool_bridge, pool_fctx);
    pool_eval
        .test_with_workspace(|wb, _| {
            let _ = wb.alloc_slice_copy(&[1u64, 2, 3]);
            Ok(())
        })
        .unwrap();
    assert_eq!(
        pool_eval.pool_len_for_test(),
        1,
        "small workspace must return to pool"
    );
    pool_eval
        .test_with_workspace(|wb, _| {
            let _big = wb.alloc_mut_slice_fill(1_200_000, 1u64); // > 8 MiB
            Ok(())
        })
        .unwrap();
    assert_eq!(
        pool_eval.pool_len_for_test(),
        0,
        "oversized >8 MiB arena popped from pool must be dropped instead of re-pooled"
    );
    let pool_eval2 = FastBackedSpecEvaluator::new(
        Arc::clone(&spec_ref),
        &pool_bridge,
        FastEvalCtx::new(&ctx_print, &[]).unwrap(),
    );
    pool_eval2
        .test_with_workspace(|wb, _| {
            let _big = wb.alloc_mut_slice_fill(1_200_000, 1u64); // > 8 MiB
            Ok(())
        })
        .unwrap();
    assert_eq!(
        pool_eval2.pool_len_for_test(),
        0,
        "fresh oversized >8 MiB workspace must not enter pool"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn fast_bfs_worker_panic_propagates_without_barrier_deadlock() {
    use crate::fast_bfs::run_fast_bfs;
    use crate::fast_ctx::{FastEvalCtx, FastSpecEvaluator, FastTransitionSink};
    use eistla_ir::{AVal, Bump};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PanicWorkerFast {
        inner: HirFastBridge,
        calls: AtomicUsize,
    }
    impl FastSpecEvaluator for PanicWorkerFast {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            self.inner.memo_counts()
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> eistla_ir::EvalResult<bool> + '_),
        ) -> eistla_ir::EvalResult<()> {
            self.inner.generate_init_fast(ctx, bump, init_op, emit)
        }
        fn generate_next_fast<'a>(
            &self,
            _ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: &mut crate::fast_ctx::StateCache<'_, 'a>,
            _next_op: OpId,
            _cur: &[AVal<'a>],
            _emit: &mut FastTransitionSink<'a, '_>,
        ) -> eistla_ir::EvalResult<()> {
            let _ = self.calls.fetch_add(1, Ordering::Relaxed);
            panic!("synthetic worker panic for barrier test");
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_op_fast(ctx, bump, cache, op, cur, next, in_prime, args)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            cache: Option<&mut crate::fast_ctx::StateCache<'_, 'a>>,
            expr: &HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> eistla_ir::EvalResult<AVal<'a>> {
            self.inner
                .eval_expr_fast(ctx, bump, cache, expr, cur, next, in_prime)
        }
    }

    let v_x = VarId(0);
    let spec_panic = Arc::new(CompiledSpec {
        root_module: "PanicSpec".to_owned(),
        module_names: vec!["PanicSpec".to_owned()],
        strings: Vec::new(),
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        vars: vec![VarDecl {
            id: v_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: v_x,
                        span: sp(1),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(1),
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: v_x,
                            span: sp(2),
                        }),
                        sp(2),
                    )),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                }),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });
    let ctx_panic = RuntimeContext::new(
        Arc::clone(&spec_panic),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let panic_fast = PanicWorkerFast {
        inner: HirFastBridge {
            hir: HirEvaluator::new(spec_panic),
        },
        calls: AtomicUsize::new(0),
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_fast_bfs(
            &panic_fast.inner.hir,
            &panic_fast,
            &ctx_panic,
            &RunConfig {
                check_deadlock: false,
                workers: 2,
                ..default_run_cfg(RunMode::Check)
            },
        );
    }));
    assert!(
        res.is_err(),
        "worker panic must propagate out of run_fast_bfs without deadlocking"
    );
}

#[test]
fn package_b1_sym_64_boundary() {
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable};

    // Both canonical_fp128_aval and Value canonical_fp128 collapse {a0} and {a64} under swap(0, 64).
    let intern = InternTable::new();
    let a0 = intern.intern_atom("a0");
    for i in 1..64 {
        let _ = intern.intern_atom(&format!("pad_{i}"));
    }
    let a64 = intern.intern_atom("a64");
    let shapes = ShapeTable::with_static_shapes(0, &[]);
    let bump = Bump::new();
    let mut swap = (0u16..65).map(AtomId).collect::<Vec<_>>();
    swap.swap(0, 64);
    let perm_fn = Value::make_func(
        (0u16..65)
            .map(|i| (Value::Atom(AtomId(i)), Value::Atom(swap[usize::from(i)])))
            .collect(),
        sp(1),
    )
    .unwrap();
    let perm_set = Value::make_set(vec![perm_fn], sp(1)).unwrap();
    let group = crate::symmetry::SymmetryGroup::from_tla_set(&perm_set, 65, sp(1)).unwrap();
    let av_0 = AVal::make_set(&[AVal::atom(a0)], &shapes, &bump, sp(1)).unwrap();
    let av_64 = AVal::make_set(&[AVal::atom(a64)], &shapes, &bump, sp(1)).unwrap();
    let fp_0 = group.canonical_fp128_aval(&[av_0], &shapes).unwrap();
    let fp_64 = group.canonical_fp128_aval(&[av_64], &shapes).unwrap();
    assert_eq!(
        fp_0, fp_64,
        "SymmetryGroup::canonical_fp128_aval must collapse {{a0}} and {{a64}} bidirectionally"
    );

    let val_0 = Value::make_set(vec![Value::Atom(a0)], sp(1)).unwrap();
    let val_64 = Value::make_set(vec![Value::Atom(a64)], sp(1)).unwrap();
    let vfp_0 = group.canonical_fp128(&State(Box::new([val_0]))).unwrap();
    let vfp_64 = group.canonical_fp128(&State(Box::new([val_64]))).unwrap();
    assert_eq!(
        vfp_0, vfp_64,
        "SymmetryGroup::canonical_fp128 (Value path) must collapse {{a0}} and {{a64}} bidirectionally"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_b1_stutter_dep_const_override() {
    let spec_const = CompiledSpec {
        root_module: "ConstStut".to_owned(),
        module_names: vec!["ConstStut".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![eistla_ir::ConstDecl {
            id: eistla_ir::ConstId(0),
            op_id: OpId(0),
            name: "C".to_owned(),
            span: sp(1),
        }],
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "C".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Constant(eistla_ir::ConstId(0)),
                level: OpLevel::Constant,
                is_recursive: false,
                overridable: true,
                span: sp(1),
            },
            OpDef {
                id: OpId(1),
                name: "PrintConst".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::PrintT,
                    args: vec![HirExpr::Int(1)],
                    span: sp(2),
                }),
                level: OpLevel::Constant,
                is_recursive: false,
                overridable: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(2),
                name: "BoxAct".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::Const {
                    op: OpId(0),
                    cid: eistla_ir::ConstId(0),
                    span: sp(3),
                }),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                span: sp(3),
            },
            OpDef {
                id: OpId(3),
                name: "PureStateX".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(4),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                span: sp(4),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    };
    let mut overrides = vec![OpId(0), OpId(1), OpId(2), OpId(3)];
    overrides[0] = OpId(1);
    let side_effects = crate::eval::compute_side_effect_ops(&spec_const, &overrides);
    let op_all_read = crate::eval::compute_op_read_vars(&spec_const, &overrides, &side_effects);
    let OpBody::Expr(box_body) = &spec_const.ops[2].body else {
        unreachable!();
    };
    let (unskippable, _) = crate::eval::expr_action_stutter_dep_vars_mask(
        &spec_const,
        &overrides,
        &side_effects,
        &op_all_read,
        box_body,
    );
    assert!(
        unskippable,
        "HirExpr::Const overridden to PrintT op must mark action property unskippable"
    );

    overrides[0] = OpId(3);
    let side_fx_pure = crate::eval::compute_side_effect_ops(&spec_const, &overrides);
    let op_read_pure = crate::eval::compute_op_read_vars(&spec_const, &overrides, &side_fx_pure);
    assert!(!side_fx_pure[0]);
    assert_eq!(op_read_pure[0], (false, 0b1));
    let (pure_unskip, pure_mask) = crate::eval::expr_action_stutter_dep_vars_mask(
        &spec_const,
        &overrides,
        &side_fx_pure,
        &op_read_pure,
        box_body,
    );
    assert!(!pure_unskip);
    assert_eq!(pure_mask, 0b1);
}

fn build_en_isolation_prop_act(v_x: VarId, loc_a: LocalId) -> HirExpr {
    let eq_local = |rhs: i64| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::LocalVar {
            local: loc_a,
            span: sp(3),
        }),
        rhs: Box::new(HirExpr::Int(rhs)),
        span: sp(3),
    };
    let vx = HirExpr::StateVar {
        var: v_x,
        span: sp(1),
    };
    HirExpr::Let {
        defs: vec![eistla_ir::LocalOpDef {
            local: loc_a,
            name: "a".to_owned(),
            params: Vec::new(),
            body: vx.clone(),
            span: sp(3),
        }],
        body: Box::new(HirExpr::Implies(
            Box::new(eq_local(0)),
            Box::new(HirExpr::Prime(
                Box::new(HirExpr::Enabled(
                    Box::new(HirExpr::And(
                        vec![
                            eq_local(1),
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(Box::new(vx), sp(3))),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(3),
                            },
                        ],
                        sp(3),
                    )),
                    sp(3),
                )),
                sp(3),
            )),
            sp(3),
        )),
        span: sp(3),
    }
}

fn build_en_isolation_spec() -> Arc<CompiledSpec> {
    let v_x = VarId(0);
    let vx = || HirExpr::StateVar {
        var: v_x,
        span: sp(1),
    };
    let mk_op = |id: u16, name: &str, level: OpLevel, line: u32, body: HirExpr| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        body: OpBody::Expr(body),
        level,
        is_recursive: false,
        overridable: false,
        span: sp(line),
    };
    Arc::new(CompiledSpec {
        root_module: "EnIsolation".to_owned(),
        module_names: vec!["EnIsolation".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: v_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                1,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            mk_op(
                1,
                "Next",
                OpLevel::Action,
                2,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                },
            ),
            mk_op(
                2,
                "PropAct",
                OpLevel::Action,
                3,
                build_en_isolation_prop_act(v_x, LocalId(0)),
            ),
            mk_op(
                3,
                "NestedUnchPrime",
                OpLevel::Action,
                4,
                HirExpr::Prime(Box::new(HirExpr::Unchanged(Box::new(vx()), sp(4))), sp(4)),
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    })
}

#[test]
fn package_b1_hir_enabled_isolation_and_unchanged_prime() {
    let spec_en = build_en_isolation_spec();
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx_en = RuntimeContext::new(Arc::clone(&spec_en), cfg, [], 1).unwrap();
    let hir = HirEvaluator::new(spec_en);
    let (s0, s1) = (
        State(Box::new([Value::Int(0)])),
        State(Box::new([Value::Int(1)])),
    );
    assert!(
        hir.eval_action_bool(
            &ctx_en,
            &HirExpr::OpCall {
                op: OpId(2),
                args: vec![],
                span: sp(3)
            },
            &s0,
            &s1
        )
        .unwrap(),
        "(LET a == x IN (a = 0) => (ENABLED (a = 1 /\\ x' = 1))') must NOT leak s0's cached `a`"
    );
    let err_unch = hir
        .eval_action_bool(
            &ctx_en,
            &HirExpr::OpCall {
                op: OpId(3),
                args: vec![],
                span: sp(4),
            },
            &s0,
            &s1,
        )
        .unwrap_err();
    assert!(matches!(err_unch.kind, EvalErrorKind::EvalFailure { .. }));
}

fn run_hir_spec_bfs(vars: &[&str], ops: Vec<OpDef>, cfg: CfgFile) -> CheckOutcome {
    let var_decls: Vec<VarDecl> = vars
        .iter()
        .enumerate()
        .map(|(i, name)| VarDecl {
            id: VarId(u16::try_from(i).expect("var id")),
            name: (*name).to_owned(),
            span: sp(1),
        })
        .collect();
    let spec = Arc::new(CompiledSpec {
        root_module: "E2Test".to_owned(),
        module_names: vec!["E2Test".to_owned()],
        strings: Vec::new(),
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        vars: var_decls,
        ops,
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("ctx");
    let eval = HirEvaluator::new(spec);
    run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check))
}

fn e2_mk_op(id: u16, name: &str, level: OpLevel, body: HirExpr) -> OpDef {
    OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        body: OpBody::Expr(body),
        level,
        is_recursive: false,
        overridable: true,
        span: sp(u32::from(id) + 1),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_e2_let_inside_prime_enabled_parity() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(2));
    let init_op = e2_mk_op(
        0,
        "Init",
        OpLevel::State,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(1),
        },
    );
    let make_next = |rhs_expr: HirExpr, enabled_body: HirExpr| {
        let let_expr = HirExpr::Let {
            defs: vec![LocalOpDef {
                local: LocalId(0),
                name: "y".to_owned(),
                params: Vec::new(),
                body: vx(),
                span: sp(3),
            }],
            body: Box::new(HirExpr::Enabled(Box::new(enabled_body), sp(3))),
            span: sp(3),
        };
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp()),
                    rhs: Box::new(rhs_expr),
                    span: sp(2),
                },
                HirExpr::Prime(Box::new(let_expr), sp(3)),
            ],
            sp(2),
        )
    };
    let loc_y = || HirExpr::LocalVar {
        local: LocalId(0),
        span: sp(3),
    };
    let pass_next = make_next(
        HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(2),
        },
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vxp()),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(loc_y()),
                rhs: Box::new(HirExpr::Int(10)),
                span: sp(3),
            }),
            span: sp(3),
        },
    );
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    match run_hir_spec_bfs(
        &["x"],
        vec![
            init_op.clone(),
            e2_mk_op(1, "Next", OpLevel::Action, pass_next),
        ],
        cfg.clone(),
    ) {
        CheckOutcome::Success(stats) => assert_eq!(stats.distinct_states, 2),
        other => panic!("expected 2 distinct states, got {other:?}"),
    }

    let sound_next = make_next(
        HirExpr::Int(1),
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp()),
                    rhs: Box::new(HirExpr::Int(99)),
                    span: sp(3),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp()),
                    rhs: Box::new(loc_y()),
                    span: sp(3),
                },
            ],
            sp(3),
        ),
    );
    match run_hir_spec_bfs(
        &["x"],
        vec![init_op, e2_mk_op(1, "Next", OpLevel::Action, sound_next)],
        cfg,
    ) {
        CheckOutcome::Success(stats) => assert_eq!(stats.distinct_states, 1),
        other => panic!("expected 1 distinct state, got {other:?}"),
    }
}

#[test]
fn package_e2_const_override_action() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(2));
    let init_x = e2_mk_op(
        0,
        "Init",
        OpLevel::State,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(1),
        },
    );
    let ov_ops = vec![
        init_x,
        e2_mk_op(
            1,
            "Next",
            OpLevel::Action,
            HirExpr::OpCall {
                op: OpId(4),
                args: Vec::new(),
                span: sp(4),
            },
        ),
        e2_mk_op(2, "Step", OpLevel::Constant, HirExpr::Bool(false)),
        e2_mk_op(
            3,
            "MyStep",
            OpLevel::Action,
            HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(vx()),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(3),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vxp()),
                        rhs: Box::new(HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(3),
                        }),
                        span: sp(3),
                    },
                ],
                sp(3),
            ),
        ),
        e2_mk_op(
            4,
            "Wrapper",
            OpLevel::Constant,
            HirExpr::OpCall {
                op: OpId(2),
                args: Vec::new(),
                span: sp(4),
            },
        ),
    ];
    let ov_cfg = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "Step".to_owned(),
            rhs: "MyStep".to_owned(),
            line: 1,
        }],
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    match run_hir_spec_bfs(&["x"], ov_ops, ov_cfg) {
        CheckOutcome::Success(stats) => assert_eq!(stats.distinct_states, 3),
        other => panic!("expected 3 distinct states, got {other:?}"),
    }
}

#[test]
fn package_e2_unchanged_cycle_safety() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let init_x = e2_mk_op(
        0,
        "Init",
        OpLevel::State,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(1),
        },
    );
    let cyc_ops = vec![
        init_x,
        e2_mk_op(
            1,
            "Next",
            OpLevel::Action,
            HirExpr::Unchanged(
                Box::new(HirExpr::OpCall {
                    op: OpId(3),
                    args: Vec::new(),
                    span: sp(4),
                }),
                sp(4),
            ),
        ),
        e2_mk_op(2, "v2", OpLevel::State, HirExpr::Tuple(vec![vx()], sp(3))),
        e2_mk_op(
            3,
            "v1",
            OpLevel::State,
            HirExpr::Tuple(
                vec![
                    vx(),
                    HirExpr::OpCall {
                        op: OpId(2),
                        args: Vec::new(),
                        span: sp(3),
                    },
                ],
                sp(3),
            ),
        ),
    ];
    let cyc_cfg = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "v2".to_owned(),
            rhs: "v1".to_owned(),
            line: 1,
        }],
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    assert!(matches!(
        run_hir_spec_bfs(&["x"], cyc_ops, cyc_cfg),
        CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { .. }, _)
    ));
}

#[test]
fn package_e2_unchanged_tuple_nested_prime_dead_branch() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(2));
    let vyp = || HirExpr::Prime(Box::new(vy()), sp(2));

    // UNCHANGED <<x, y'>> rejects nested prime even on dead branch.
    let init_xy = e2_mk_op(
        0,
        "Init",
        OpLevel::State,
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vy()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ],
            sp(1),
        ),
    );
    let nested_next = e2_mk_op(
        1,
        "Next",
        OpLevel::Action,
        HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vxp()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(2),
                        },
                        HirExpr::Unchanged(
                            Box::new(HirExpr::Tuple(vec![vx(), vyp()], sp(2))),
                            sp(2),
                        ),
                    ],
                    sp(2),
                ),
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vxp()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vyp()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                ),
            ],
            sp(2),
        ),
    );
    assert!(matches!(
        run_hir_spec_bfs(
            &["x", "y"],
            vec![init_xy, nested_next],
            CfgFile {
                init: Some("Init".to_owned()),
                next: Some("Next".to_owned()),
                ..CfgFile::default()
            }
        ),
        CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { .. }, _)
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_e2_let_mutual_recursion() {
    let make_let = |inner_body: HirExpr| {
        let mk_fn = |fid: u16, name: &str, pid: u16, base_res: bool, call_fid: u16| LocalOpDef {
            local: LocalId(fid),
            name: name.to_owned(),
            params: vec![OpParam {
                local: LocalId(pid),
                name: "n".to_owned(),
                arity: 0,
            }],
            body: HirExpr::If {
                cond: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(pid),
                        span: sp(3),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                }),
                then_br: Box::new(HirExpr::Bool(base_res)),
                else_br: Box::new(HirExpr::LocalCall {
                    local: LocalId(call_fid),
                    args: vec![HirExpr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(pid),
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(3),
                    }],
                    span: sp(3),
                }),
                span: sp(3),
            },
            span: sp(3),
        };
        HirExpr::Let {
            defs: vec![mk_fn(0, "Even", 1, true, 2), mk_fn(2, "Odd", 3, false, 0)],
            body: Box::new(inner_body),
            span: sp(3),
        }
    };
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let next_body = make_let(HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                }),
                span: sp(2),
            },
            HirExpr::LocalCall {
                local: LocalId(0),
                args: vec![HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(4)),
                    span: sp(2),
                }],
                span: sp(2),
            },
        ],
        sp(2),
    ));
    let inv_body = make_let(HirExpr::LocalCall {
        local: LocalId(0),
        args: vec![HirExpr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp(4),
        }],
        span: sp(4),
    });
    let ops = vec![
        e2_mk_op(
            0,
            "Init",
            OpLevel::State,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(1),
            },
        ),
        e2_mk_op(1, "Next", OpLevel::Action, next_body),
        e2_mk_op(2, "Inv", OpLevel::State, inv_body),
    ];
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["Inv".to_owned()],
        ..CfgFile::default()
    };
    // At x = 0, Even(4) = TRUE steps to x = 1; at x = 1, Even(5) = FALSE stops,
    // exercising both true and false branches of mutual LET RECURSIVE (Even/Odd).
    match run_hir_spec_bfs(&["x"], ops, cfg) {
        CheckOutcome::Success(stats) => assert_eq!(stats.distinct_states, 2),
        other => panic!("expected 2 distinct states for mutual LET RECURSIVE, got {other:?}"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn liveness_quantified_atom_record_edge_and_quantified_fairness() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));

    // (a) \A p \in {p1, p2} : <>(x = p) with x = p1 violates liveness (previously Unbound local).
    let mk_atom_op = |id: u16, name: &str, cid: u16| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level: OpLevel::Constant,
        span: sp(1),
        body: OpBody::Constant(ConstId(cid)),
        overridable: true,
    };
    let p1_ref = HirExpr::Const {
        cid: ConstId(0),
        op: OpId(2),
        span: sp(1),
    };
    let p2_ref = HirExpr::Const {
        cid: ConstId(1),
        op: OpId(3),
        span: sp(1),
    };
    let atom_prop = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::SetEnum(vec![p1_ref.clone(), p2_ref], sp(2))),
            span: sp(2),
        }],
        body: Box::new(HirExpr::Eventually(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(2),
                }),
                span: sp(2),
            }),
            sp(2),
        )),
        span: sp(2),
    };
    let atom_spec = Arc::new(CompiledSpec {
        root_module: "AtomLive".to_owned(),
        module_names: vec!["AtomLive".to_owned()],
        strings: vec!["a".to_owned()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                op_id: OpId(2),
                name: "p1".to_owned(),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                op_id: OpId(3),
                name: "p2".to_owned(),
                span: sp(1),
            },
        ],
        declared_atoms: vec!["p1".to_owned(), "p2".to_owned()],
        ops: vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(p1_ref),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp()),
                    rhs: Box::new(vx()),
                    span: sp(1),
                },
            ),
            mk_atom_op(2, "p1", 0),
            mk_atom_op(3, "p2", 1),
            e2_mk_op(4, "PropAtom", OpLevel::Temporal, atom_prop),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let atom_cfg = CfgFile {
        constants: vec![
            ConstBinding::Assign {
                lhs: "p1".to_owned(),
                value: CfgValue::ModelValue("p1".to_owned()),
                line: 1,
            },
            ConstBinding::Assign {
                lhs: "p2".to_owned(),
                value: CfgValue::ModelValue("p2".to_owned()),
                line: 1,
            },
        ],
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["PropAtom".to_owned()],
        ..CfgFile::default()
    };
    let atom_ctx = RuntimeContext::new(Arc::clone(&atom_spec), atom_cfg, [], 1).unwrap();
    let atom_eval = HirEvaluator::new(atom_spec);
    let atom_out = run_bfs(&atom_eval, &atom_ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(
            atom_out,
            CheckOutcome::Violated(eistla_ir::Violation::Temporal { .. }, _)
        ),
        "Atom temporal quantifier must detect violation cleanly, got {atom_out:?}"
    );

    // (b) Record & (c) EdgePred inside temporal quantifiers pass cleanly.
    let rec_val = HirExpr::RecordCtor(vec![(StrId(0), HirExpr::Int(1))], sp(1));
    let rec_prop = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::SetEnum(vec![rec_val.clone()], sp(2))),
            span: sp(2),
        }],
        body: Box::new(HirExpr::Eventually(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(2),
                }),
                span: sp(2),
            }),
            sp(2),
        )),
        span: sp(2),
    };
    let edge_wf_prop = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(3))),
            span: sp(3),
        }],
        body: Box::new(HirExpr::WeakFairness {
            vars: Box::new(vx()),
            action: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vxp()),
                rhs: Box::new(rec_val.clone()),
                span: sp(3),
            }),
            span: sp(3),
        }),
        span: sp(3),
    };
    let edge_box_prop = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(2)),
            set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(4))),
            span: sp(4),
        }],
        body: Box::new(HirExpr::Eventually(
            Box::new(HirExpr::BoxAction {
                action: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::FieldAccess {
                        record: Box::new(vxp()),
                        field: StrId(0),
                        span: sp(4),
                    }),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(2),
                        span: sp(4),
                    }),
                    span: sp(4),
                }),
                vars: Box::new(vx()),
                span: sp(4),
            }),
            sp(4),
        )),
        span: sp(4),
    };
    let rec_spec = Arc::new(CompiledSpec {
        root_module: "RecEdge".to_owned(),
        module_names: vec!["RecEdge".to_owned()],
        strings: vec!["a".to_owned()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(rec_val.clone()),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp()),
                    rhs: Box::new(rec_val),
                    span: sp(1),
                },
            ),
            e2_mk_op(2, "PropRec", OpLevel::Temporal, rec_prop),
            e2_mk_op(3, "PropWF", OpLevel::Temporal, edge_wf_prop),
            e2_mk_op(4, "PropBox", OpLevel::Temporal, edge_box_prop),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let rec_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec![
            "PropRec".to_owned(),
            "PropWF".to_owned(),
            "PropBox".to_owned(),
        ],
        ..CfgFile::default()
    };
    let rec_ctx = RuntimeContext::new(Arc::clone(&rec_spec), rec_cfg, [], 1).unwrap();
    let evaluator = HirEvaluator::new(rec_spec);
    let rec_out = run_bfs(&evaluator, &rec_ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(rec_out, CheckOutcome::Success(_)),
        "Record + EdgePred temporal quantifiers must succeed, got {rec_out:?}"
    );

    // (d) Quantified fairness \A i \in {1, 2} : WF_x(SetTo(i)) in SPECIFICATION makes []<>(x = 2) pass.
    let set_to = OpDef {
        id: OpId(1),
        name: "SetTo".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: LocalId(0),
            name: "i".to_owned(),
            arity: 0,
        }],
        is_recursive: false,
        level: OpLevel::Action,
        span: sp(2),
        body: OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vxp()),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp(2),
            }),
            span: sp(2),
        }),
        overridable: false,
    };
    let next_q = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(HirExpr::SetEnum(
                vec![HirExpr::Int(1), HirExpr::Int(2)],
                sp(3),
            )),
            span: sp(3),
        }],
        body: Box::new(HirExpr::OpCall {
            op: OpId(1),
            args: vec![HirExpr::LocalVar {
                local: LocalId(1),
                span: sp(3),
            }],
            span: sp(3),
        }),
        span: sp(3),
    };
    let q_fair = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(2)),
            set: Box::new(HirExpr::SetEnum(
                vec![HirExpr::Int(1), HirExpr::Int(2)],
                sp(4),
            )),
            span: sp(4),
        }],
        body: Box::new(HirExpr::WeakFairness {
            vars: Box::new(vx()),
            action: Box::new(HirExpr::OpCall {
                op: OpId(1),
                args: vec![HirExpr::LocalVar {
                    local: LocalId(2),
                    span: sp(4),
                }],
                span: sp(4),
            }),
            span: sp(4),
        }),
        span: sp(4),
    };
    let spec_q = HirExpr::And(
        vec![
            HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(4),
            },
            HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(2),
                    args: Vec::new(),
                    span: sp(4),
                }),
                vars: Box::new(vx()),
                span: sp(4),
            },
            q_fair,
        ],
        sp(4),
    );
    let prop_inf_2 = HirExpr::Always(
        Box::new(HirExpr::Eventually(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(5),
            }),
            sp(5),
        )),
        sp(5),
    );
    let qf_out = run_hir_spec_bfs(
        &["x"],
        vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(1),
                },
            ),
            set_to,
            e2_mk_op(2, "Next", OpLevel::Action, next_q),
            e2_mk_op(3, "Spec", OpLevel::Temporal, spec_q),
            e2_mk_op(4, "Prop", OpLevel::Temporal, prop_inf_2),
        ],
        CfgFile {
            specification: Some("Spec".to_owned()),
            properties: vec!["Prop".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(qf_out, CheckOutcome::Success(_)),
        "Quantified WF fairness must hold for []<>(x = 2), got {qf_out:?}"
    );
}

#[test]
fn simulation_liveness_loop_back_to_init_preserves_action_label() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "SimLabel".to_owned(),
        module_names: vec!["SimLabel".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![e2_mk_op(
            0,
            "PropAlwaysOne",
            OpLevel::Temporal,
            HirExpr::Eventually(
                Box::new(HirExpr::Always(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vx),
                        rhs: Box::new(HirExpr::Int(9)),
                        span: sp(2),
                    }),
                    sp(2),
                )),
                sp(2),
            ),
        )],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let trace = vec![
        TraceState {
            action_label: "Initial predicate".to_owned(),
            state: State(vec![Value::Int(0)].into()),
        },
        TraceState {
            action_label: "StepUp".to_owned(),
            state: State(vec![Value::Int(1)].into()),
        },
        TraceState {
            action_label: "WrapToZero".to_owned(),
            state: State(vec![Value::Int(0)].into()),
        },
    ];
    let props = vec![("PropAlwaysOne".to_owned(), OpId(0))];
    let v = crate::liveness::check_trace_liveness(&eval, &ctx, &[], &props, &trace)
        .unwrap()
        .expect("liveness violation expected");
    let eistla_ir::Violation::Temporal { trace: ce, .. } = v else {
        panic!("expected temporal violation");
    };
    assert_eq!(ce[0].action_label, "Initial predicate");
    assert!(ce.len() >= 2);
    for step in &ce[1..] {
        assert_ne!(
            step.action_label, "Initial predicate",
            "edge returning to init state 0 must not be labeled Initial predicate: {ce:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn init_checks_assert_returns_exit_75_and_hir_lazy_prime_parity() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let assert_boom = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp(2),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "InitAssert".to_owned(),
        module_names: vec!["InitAssert".to_owned()],
        strings: vec!["INIT_PROP_BOOM".to_owned()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            e2_mk_op(1, "Next", OpLevel::Action, HirExpr::Bool(false)),
            e2_mk_op(2, "Prop", OpLevel::State, assert_boom.clone()),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        properties: vec!["Prop".to_owned()],
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let run_cfg = default_run_cfg(RunMode::Check);
    let outcome = run_bfs(&eval, &ctx, &run_cfg);
    let (code, _) = format_outcome_and_exit_code(&outcome, &eval, &ctx, &run_cfg);
    assert_eq!(code, 75, "init_checks Assert must exit 75 like TLC");

    // HirEvaluator higher-order lazy unused arg + LET evaluated under Prime.
    let pick_op = OpDef {
        id: OpId(2),
        name: "Pick".to_owned(),
        module: ModuleId(0),
        params: vec![
            OpParam {
                local: LocalId(0),
                name: "flag".to_owned(),
                arity: 0,
            },
            OpParam {
                local: LocalId(1),
                name: "a".to_owned(),
                arity: 0,
            },
            OpParam {
                local: LocalId(2),
                name: "b".to_owned(),
                arity: 0,
            },
        ],
        is_recursive: false,
        level: OpLevel::Constant,
        span: sp(2),
        body: OpBody::Expr(HirExpr::If {
            cond: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp(2),
            }),
            then_br: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp(2),
            }),
            else_br: Box::new(HirExpr::LocalVar {
                local: LocalId(2),
                span: sp(2),
            }),
            span: sp(2),
        }),
        overridable: false,
    };
    let let_prime_next = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vy()), sp(3))),
                rhs: Box::new(HirExpr::Int(5)),
                span: sp(3),
            },
            HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: LocalId(3),
                    name: "a".to_owned(),
                    params: Vec::new(),
                    body: vy(),
                    span: sp(3),
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(3))),
                    rhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::LocalVar {
                            local: LocalId(3),
                            span: sp(3),
                        }),
                        sp(3),
                    )),
                    span: sp(3),
                }),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let lazy_out = run_hir_spec_bfs(
        &["x", "y"],
        vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::OpCall {
                                op: OpId(2),
                                args: vec![HirExpr::Bool(true), HirExpr::Int(0), assert_boom],
                                span: sp(1),
                            }),
                            span: sp(1),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vy()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(1),
                        },
                    ],
                    sp(1),
                ),
            ),
            e2_mk_op(1, "Next", OpLevel::Action, let_prime_next),
            pick_op,
            e2_mk_op(
                3,
                "Inv",
                OpLevel::State,
                HirExpr::Or(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::Int(5)),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                ),
            ),
        ],
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(lazy_out, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "HirEvaluator lazy arg + LET under Prime must hold with 2 states, got {lazy_out:?}"
    );

    // Init invariant eval/Assert exits 75 (in bfs and fast_bfs) while post-init invariant Assert exits 76.
    let assert_boom = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp(2),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));
    let make_inv_assert_spec = |inv_body: HirExpr| {
        Arc::new(CompiledSpec {
            root_module: "InvInitAssert".to_owned(),
            module_names: vec!["InvInitAssert".to_owned()],
            strings: vec!["INV_INIT_BOOM".to_owned()],
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                e2_mk_op(
                    0,
                    "Init",
                    OpLevel::State,
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vx()),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(1),
                    },
                ),
                e2_mk_op(
                    1,
                    "Next",
                    OpLevel::Action,
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vxp()),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(1),
                    },
                ),
                e2_mk_op(2, "Inv", OpLevel::State, inv_body),
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        })
    };
    let inv_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["Inv".to_owned()],
        ..CfgFile::default()
    };
    let spec_init_boom = make_inv_assert_spec(assert_boom.clone());
    let ctx_init_boom =
        RuntimeContext::new(Arc::clone(&spec_init_boom), inv_cfg.clone(), [], 1).unwrap();
    let eval_init_boom = HirEvaluator::new(Arc::clone(&spec_init_boom));
    let bridge_init_boom = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec_init_boom)),
    };
    let run_cfg = default_run_cfg(RunMode::Check);
    for outcome in [
        run_bfs(&eval_init_boom, &ctx_init_boom, &run_cfg),
        crate::fast_bfs::run_fast_bfs(
            &bridge_init_boom.hir,
            &bridge_init_boom,
            &ctx_init_boom,
            &run_cfg,
        ),
    ] {
        let (code, _) =
            format_outcome_and_exit_code(&outcome, &eval_init_boom, &ctx_init_boom, &run_cfg);
        assert_eq!(
            code, 75,
            "init-state invariant Assert must exit 75: {outcome:?}"
        );
    }

    let post_init_inv = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(2),
        }),
        then_br: Box::new(HirExpr::Bool(true)),
        else_br: Box::new(assert_boom),
        span: sp(2),
    };
    let spec_post_boom = make_inv_assert_spec(post_init_inv);
    let ctx_post_boom = RuntimeContext::new(Arc::clone(&spec_post_boom), inv_cfg, [], 1).unwrap();
    let eval_post_boom = HirEvaluator::new(Arc::clone(&spec_post_boom));
    let bridge_post_boom = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec_post_boom)),
    };
    for outcome in [
        run_bfs(&eval_post_boom, &ctx_post_boom, &run_cfg),
        crate::fast_bfs::run_fast_bfs(
            &bridge_post_boom.hir,
            &bridge_post_boom,
            &ctx_post_boom,
            &run_cfg,
        ),
    ] {
        let (code, _) =
            format_outcome_and_exit_code(&outcome, &eval_post_boom, &ctx_post_boom, &run_cfg);
        assert_eq!(
            code, 76,
            "post-init invariant Assert must exit 76: {outcome:?}"
        );
    }

    // HirEvaluator StateVar priming parity: Op(a) == a' = 1 - a / OpEqSame(a) == a' = a.
    let loc_a = LocalId(0);
    let la_prime = HirExpr::Prime(
        Box::new(HirExpr::LocalVar {
            local: loc_a,
            span: sp(2),
        }),
        sp(2),
    );
    let op_flip = OpDef {
        id: OpId(2),
        name: "Flip".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: loc_a,
            name: "a".to_owned(),
            arity: 0,
        }],
        is_recursive: false,
        level: OpLevel::Action,
        span: sp(2),
        body: OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(la_prime.clone()),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::LocalVar {
                    local: loc_a,
                    span: sp(2),
                }),
                span: sp(2),
            }),
            span: sp(2),
        }),
        overridable: false,
    };
    let op_same = OpDef {
        id: OpId(3),
        name: "Same".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: loc_a,
            name: "a".to_owned(),
            arity: 0,
        }],
        is_recursive: false,
        level: OpLevel::Action,
        span: sp(3),
        body: OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(la_prime),
            rhs: Box::new(HirExpr::LocalVar {
                local: loc_a,
                span: sp(3),
            }),
            span: sp(3),
        }),
        overridable: false,
    };
    let prop_box_flip = e2_mk_op(
        4,
        "PropFlip",
        OpLevel::Temporal,
        HirExpr::BoxAction {
            action: Box::new(HirExpr::OpCall {
                op: OpId(2),
                args: vec![vx()],
                span: sp(4),
            }),
            vars: Box::new(vx()),
            span: sp(4),
        },
    );
    let prop_box_same = e2_mk_op(
        5,
        "PropSame",
        OpLevel::Temporal,
        HirExpr::BoxAction {
            action: Box::new(HirExpr::OpCall {
                op: OpId(3),
                args: vec![vx()],
                span: sp(4),
            }),
            vars: Box::new(vx()),
            span: sp(4),
        },
    );
    let ops_sv_prime = vec![
        e2_mk_op(
            0,
            "Init",
            OpLevel::State,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(1),
            },
        ),
        e2_mk_op(
            1,
            "Next",
            OpLevel::Action,
            HirExpr::OpCall {
                op: OpId(2),
                args: vec![vx()],
                span: sp(2),
            },
        ),
        op_flip,
        op_same,
        prop_box_flip,
        prop_box_same,
    ];
    let pass_sv = run_hir_spec_bfs(
        &["x"],
        ops_sv_prime.clone(),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec!["PropFlip".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(pass_sv, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "HirEvaluator Flip(x) in Next & PropFlip must reach 2 states: {pass_sv:?}"
    );
    let fail_sv = run_hir_spec_bfs(
        &["x"],
        ops_sv_prime,
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec!["PropSame".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(
            fail_sv,
            CheckOutcome::Violated(eistla_ir::Violation::ActionProperty { .. }, _)
        ),
        "HirEvaluator Same(x) in PropSame must detect violation: {fail_sv:?}"
    );

    // ActionSolver: Hold(a) == UNCHANGED a called as Next == Hold(x) (1 state).
    let op_hold = OpDef {
        id: OpId(2),
        name: "Hold".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: loc_a,
            name: "a".to_owned(),
            arity: 0,
        }],
        is_recursive: false,
        level: OpLevel::Action,
        span: sp(2),
        body: OpBody::Expr(HirExpr::Unchanged(
            Box::new(HirExpr::LocalVar {
                local: loc_a,
                span: sp(2),
            }),
            sp(2),
        )),
        overridable: false,
    };
    let hold_out = run_hir_spec_bfs(
        &["x"],
        vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::OpCall {
                    op: OpId(2),
                    args: vec![vx()],
                    span: sp(2),
                },
            ),
            op_hold,
        ],
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(hold_out, CheckOutcome::Success(ref s) if s.distinct_states == 1),
        "HirEvaluator Hold(x) == UNCHANGED x must succeed with 1 distinct state: {hold_out:?}"
    );

    // HirEvaluator contiguous LET groups separated by 0-arg def (F, G | a0 | H) + HO arg memo.
    let (lf, lg, la0, lh, ln) = (LocalId(1), LocalId(2), LocalId(3), LocalId(4), LocalId(5));
    let mut_let_inv = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: lf,
                name: "F".to_owned(),
                params: vec![OpParam {
                    local: loc_a,
                    name: "a".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: loc_a,
                        span: sp(3),
                    }),
                    rhs: Box::new(vx()),
                    span: sp(3),
                },
                span: sp(3),
            },
            LocalOpDef {
                local: lg,
                name: "G".to_owned(),
                params: vec![OpParam {
                    local: ln,
                    name: "b".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::LocalCall {
                    local: lf,
                    args: vec![HirExpr::LocalVar {
                        local: ln,
                        span: sp(3),
                    }],
                    span: sp(3),
                },
                span: sp(3),
            },
            LocalOpDef {
                local: la0,
                name: "a0".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: lf,
                    args: vec![HirExpr::Int(2)],
                    span: sp(3),
                },
                span: sp(3),
            },
            LocalOpDef {
                local: lh,
                name: "H".to_owned(),
                params: vec![OpParam {
                    local: ln,
                    name: "n".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: ln,
                        span: sp(3),
                    }),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: la0,
                        span: sp(3),
                    }),
                    span: sp(3),
                },
                span: sp(3),
            },
        ],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::LocalCall {
                    local: lg,
                    args: vec![HirExpr::Int(3)],
                    span: sp(3),
                }),
                rhs: Box::new(HirExpr::LocalCall {
                    local: lh,
                    args: vec![HirExpr::Int(4)],
                    span: sp(3),
                }),
                span: sp(3),
            }),
            rhs: Box::new(HirExpr::Int(9)),
            span: sp(3),
        }),
        span: sp(3),
    };
    let eq_self = OpDef {
        id: OpId(2),
        name: "EqSelf".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: loc_a,
            name: "u".to_owned(),
            arity: 0,
        }],
        is_recursive: false,
        level: OpLevel::State,
        span: sp(4),
        body: OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: loc_a,
                span: sp(4),
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: loc_a,
                span: sp(4),
            }),
            span: sp(4),
        }),
        overridable: false,
    };
    let apply_ho = OpDef {
        id: OpId(3),
        name: "Apply".to_owned(),
        module: ModuleId(0),
        params: vec![
            OpParam {
                local: LocalId(10),
                name: "Fn".to_owned(),
                arity: 1,
            },
            OpParam {
                local: LocalId(11),
                name: "v".to_owned(),
                arity: 0,
            },
        ],
        is_recursive: false,
        level: OpLevel::State,
        span: sp(4),
        body: OpBody::Expr(HirExpr::LocalCall {
            local: LocalId(10),
            args: vec![HirExpr::LocalVar {
                local: LocalId(11),
                span: sp(4),
            }],
            span: sp(4),
        }),
        overridable: false,
    };
    let rand_ho = HirExpr::OpCall {
        op: OpId(3),
        args: vec![
            HirExpr::OpRef {
                op: OpId(2),
                span: sp(4),
            },
            HirExpr::Builtin {
                op: BuiltinOp::RandomElement,
                args: vec![HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(1_000_000)),
                    span: sp(4),
                }],
                span: sp(4),
            },
        ],
        span: sp(4),
    };
    let ho_let_out = run_hir_spec_bfs(
        &["x"],
        vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::Unchanged(Box::new(vx()), sp(2)),
            ),
            eq_self,
            apply_ho,
            e2_mk_op(
                4,
                "Inv",
                OpLevel::State,
                HirExpr::And(vec![mut_let_inv, rand_ho], sp(4)),
            ),
        ],
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(ho_let_out, CheckOutcome::Success(ref s) if s.distinct_states == 1),
        "HirEvaluator contiguous LET groups + per-call RandomElement memo must pass: {ho_let_out:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn interleaved_let_rec_runtime_ho_const_act_and_sym_lazy_fp128() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let loc_n = LocalId(0);
    let loc_even = LocalId(1);
    let loc_odd = LocalId(2);
    let loc_x0 = LocalId(3);
    let loc_k = LocalId(4);
    let loc_v = LocalId(5);
    let param_n = || OpParam {
        local: loc_n,
        name: "n".to_owned(),
        arity: 0,
    };
    let n_eq_0 = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::LocalVar {
            local: loc_n,
            span: sp(1),
        }),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(1),
    };
    let n_minus = |rhs_expr: HirExpr| HirExpr::BinOp {
        op: BinOp::Sub,
        lhs: Box::new(HirExpr::LocalVar {
            local: loc_n,
            span: sp(1),
        }),
        rhs: Box::new(rhs_expr),
        span: sp(1),
    };
    let even_def = LocalOpDef {
        local: loc_even,
        name: "Even".to_owned(),
        params: vec![param_n()],
        body: HirExpr::If {
            cond: Box::new(n_eq_0.clone()),
            then_br: Box::new(HirExpr::Bool(true)),
            else_br: Box::new(HirExpr::LocalCall {
                local: loc_odd,
                args: vec![n_minus(HirExpr::Int(1))],
                span: sp(1),
            }),
            span: sp(1),
        },
        span: sp(1),
    };
    // Case 1: [Even, x0 == Even(4), Odd] IN x0
    let case1 = HirExpr::Let {
        defs: vec![
            even_def.clone(),
            LocalOpDef {
                local: loc_x0,
                name: "x0".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: loc_even,
                    args: vec![HirExpr::Int(4)],
                    span: sp(1),
                },
                span: sp(1),
            },
            LocalOpDef {
                local: loc_odd,
                name: "Odd".to_owned(),
                params: vec![param_n()],
                body: HirExpr::If {
                    cond: Box::new(n_eq_0.clone()),
                    then_br: Box::new(HirExpr::Bool(false)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![n_minus(HirExpr::Int(1))],
                        span: sp(1),
                    }),
                    span: sp(1),
                },
                span: sp(1),
            },
        ],
        body: Box::new(HirExpr::LocalVar {
            local: loc_x0,
            span: sp(1),
        }),
        span: sp(1),
    };
    // Case 2: [Even, k == 1, Odd] IN Even(4)
    let case2 = HirExpr::Let {
        defs: vec![
            even_def.clone(),
            LocalOpDef {
                local: loc_k,
                name: "k".to_owned(),
                params: Vec::new(),
                body: HirExpr::Int(1),
                span: sp(1),
            },
            LocalOpDef {
                local: loc_odd,
                name: "Odd".to_owned(),
                params: vec![param_n()],
                body: HirExpr::If {
                    cond: Box::new(n_eq_0.clone()),
                    then_br: Box::new(HirExpr::Bool(false)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![n_minus(HirExpr::LocalVar {
                            local: loc_k,
                            span: sp(1),
                        })],
                        span: sp(1),
                    }),
                    span: sp(1),
                },
                span: sp(1),
            },
        ],
        body: Box::new(HirExpr::LocalCall {
            local: loc_even,
            args: vec![HirExpr::Int(4)],
            span: sp(1),
        }),
        span: sp(1),
    };
    // Case 3 (terminating): [Even, x0 == Even(2), Odd(n) == IF n = 0 THEN FALSE ELSE IF n = 3 THEN (IF x0 THEN Even(n-1) ELSE FALSE) ELSE Even(n-1)] IN Odd(3)
    let case3 = HirExpr::Let {
        defs: vec![
            even_def,
            LocalOpDef {
                local: loc_x0,
                name: "x0".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: loc_even,
                    args: vec![HirExpr::Int(2)],
                    span: sp(1),
                },
                span: sp(1),
            },
            LocalOpDef {
                local: loc_odd,
                name: "Odd".to_owned(),
                params: vec![param_n()],
                body: HirExpr::If {
                    cond: Box::new(n_eq_0),
                    then_br: Box::new(HirExpr::Bool(false)),
                    else_br: Box::new(HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: loc_n,
                                span: sp(1),
                            }),
                            rhs: Box::new(HirExpr::Int(3)),
                            span: sp(1),
                        }),
                        then_br: Box::new(HirExpr::If {
                            cond: Box::new(HirExpr::LocalVar {
                                local: loc_x0,
                                span: sp(1),
                            }),
                            then_br: Box::new(HirExpr::LocalCall {
                                local: loc_even,
                                args: vec![n_minus(HirExpr::Int(1))],
                                span: sp(1),
                            }),
                            else_br: Box::new(HirExpr::Bool(false)),
                            span: sp(1),
                        }),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: loc_even,
                            args: vec![n_minus(HirExpr::Int(1))],
                            span: sp(1),
                        }),
                        span: sp(1),
                    }),
                    span: sp(1),
                },
                span: sp(1),
            },
        ],
        body: Box::new(HirExpr::LocalCall {
            local: loc_odd,
            args: vec![HirExpr::Int(3)],
            span: sp(1),
        }),
        span: sp(1),
    };
    let all_cases = HirExpr::And(vec![case1, case2, case3], sp(1));
    let out_let = run_hir_spec_bfs(
        &["x"],
        vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        all_cases.clone(),
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(HirExpr::Int(1)),
                                rhs: Box::new(vx()),
                                span: sp(2),
                            }),
                            span: sp(2),
                        },
                    ],
                    sp(2),
                ),
            ),
            e2_mk_op(2, "Inv", OpLevel::State, all_cases),
        ],
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            ..CfgFile::default()
        },
    );
    assert!(
        matches!(out_let, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "interleaved LET RECURSIVE Cases 1-3 in Inv & Next must pass: {out_let:?}"
    );

    // Higher-order CONSTANT F(_) <- ActOp allowed; 0-ary CONSTANT c <- StateOp rejected.
    let spec_ho_const = CompiledSpec {
        root_module: "HoConstAct".to_owned(),
        module_names: vec!["HoConstAct".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                name: "F".to_owned(),
                op_id: OpId(0),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                name: "c".to_owned(),
                op_id: OpId(1),
                span: sp(1),
            },
        ],
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "F".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: loc_v,
                    name: "u".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
            OpDef {
                id: OpId(1),
                name: "c".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(1)),
                overridable: true,
            },
            OpDef {
                id: OpId(2),
                name: "ActOp".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: loc_v,
                    name: "u".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(2),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: loc_v,
                        span: sp(2),
                    }),
                    span: sp(2),
                }),
                overridable: false,
            },
            e2_mk_op(3, "StateOp", OpLevel::State, vx()),
            e2_mk_op(
                4,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                },
            ),
            e2_mk_op(
                5,
                "Next",
                OpLevel::Action,
                HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![HirExpr::Int(1)],
                    span: sp(4),
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: Some(OpId(4)),
        default_next: Some(OpId(5)),
        default_spec: None,
    };
    let cfg_ho = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![
            ConstBinding::Assign {
                lhs: "c".to_owned(),
                value: CfgValue::Int(0),
                line: 1,
            },
            ConstBinding::Substitute {
                lhs: "F".to_owned(),
                rhs: "ActOp".to_owned(),
                line: 2,
            },
        ],
        ..CfgFile::default()
    };
    let spec_arc = Arc::new(spec_ho_const);
    let ctx_ho =
        RuntimeContext::new(Arc::clone(&spec_arc), cfg_ho, [], 1).expect("HO act override allowed");
    let eval_ho = HirEvaluator::new(spec_arc.clone());
    let res_ho = run_bfs(&eval_ho, &ctx_ho, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(res_ho, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "CONSTANT F(_) <- ActOp must explore 2 states: {res_ho:?}"
    );

    let bad_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        constants: vec![
            ConstBinding::Substitute {
                lhs: "c".to_owned(),
                rhs: "StateOp".to_owned(),
                line: 1,
            },
            ConstBinding::Substitute {
                lhs: "F".to_owned(),
                rhs: "ActOp".to_owned(),
                line: 2,
            },
        ],
        ..CfgFile::default()
    };
    match RuntimeContext::new(spec_arc, bad_cfg, [], 1) {
        Err(err_zero) => assert!(err_zero.to_string().contains("non-constant operator")),
        Ok(_) => panic!("0-ary CONSTANT <- StateOp must remain rejected"),
    }

    // RuntimeContext::canonical_fp128 canonicalizes finite LazySet before symmetry fingerprinting.
    let spec_sym = Arc::new(CompiledSpec {
        root_module: "SymLazy".to_owned(),
        module_names: vec!["SymLazy".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![ConstDecl {
            id: ConstId(0),
            name: "S".to_owned(),
            op_id: OpId(0),
            span: sp(1),
        }],
        declared_atoms: vec!["a1".to_owned(), "a2".to_owned()],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "S".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
            e2_mk_op(
                1,
                "Sym",
                OpLevel::Constant,
                HirExpr::Builtin {
                    op: BuiltinOp::Permutations,
                    args: vec![HirExpr::Const {
                        cid: ConstId(0),
                        op: OpId(0),
                        span: sp(1),
                    }],
                    span: sp(1),
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg_sym = CfgFile {
        constants: vec![ConstBinding::Assign {
            lhs: "S".to_owned(),
            value: CfgValue::Set(vec![
                CfgValue::ModelValue("a1".to_owned()),
                CfgValue::ModelValue("a2".to_owned()),
            ]),
            line: 1,
        }],
        symmetry: Some("Sym".to_owned()),
        ..CfgFile::default()
    };
    let ctx_sym = RuntimeContext::new(spec_sym, cfg_sym, [], 1).unwrap();
    let lazy_val = Value::LazySet(Arc::new(eistla_ir::LazySet::Subset(
        Value::make_set(vec![Value::Atom(eistla_ir::AtomId(0))], sp(1)).unwrap(),
    )));
    let canon_val = lazy_val.to_canonical().unwrap();
    let st_lazy = State(Box::new([lazy_val]));
    let st_canon = State(Box::new([canon_val]));
    assert_eq!(
        ctx_sym.canonical_fp128(&st_lazy).unwrap(),
        ctx_sym.canonical_fp128(&st_canon).unwrap()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn symmetry_liveness_preserves_unpermuted_transitions() {
    // Nodes = {n1, n2}, SYMMETRY Permutations(Nodes)
    // Next == who' \in Nodes /\ who' # who /\ y' = IF who = n1 /\ who' = n2 THEN y_if_fwd ELSE 0
    // Wait: canonical state keeps who=n1; transition (n1 -> n2) maps canonically to who=n1,
    // so checking Next on canonicalized dst would falsely fail who' # who without raw edge_targets.
    let make_spec = |y_fwd: i64| {
        let vx_who = || HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        };
        let vx_y = || HirExpr::StateVar {
            var: VarId(1),
            span: sp(1),
        };
        let c_nodes = || HirExpr::Const {
            cid: ConstId(0),
            op: OpId(0),
            span: sp(1),
        };
        let init_e = HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx_who()),
                    rhs: Box::new(HirExpr::Const {
                        cid: ConstId(1),
                        op: OpId(1),
                        span: sp(1),
                    }),
                    span: sp(1),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx_y()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ],
            sp(1),
        );
        let who_p = || HirExpr::Prime(Box::new(vx_who()), sp(2));
        let n1 = || HirExpr::Const {
            cid: ConstId(1),
            op: OpId(1),
            span: sp(2),
        };
        let n2 = || HirExpr::Const {
            cid: ConstId(2),
            op: OpId(2),
            span: sp(2),
        };
        let next_e = HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(who_p()),
                    rhs: Box::new(c_nodes()),
                    span: sp(2),
                },
                HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(who_p()),
                    rhs: Box::new(vx_who()),
                    span: sp(2),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx_y()), sp(2))),
                    rhs: Box::new(HirExpr::If {
                        cond: Box::new(HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(vx_who()),
                                    rhs: Box::new(n1()),
                                    span: sp(2),
                                },
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(who_p()),
                                    rhs: Box::new(n2()),
                                    span: sp(2),
                                },
                            ],
                            sp(2),
                        )),
                        then_br: Box::new(HirExpr::Int(y_fwd)),
                        else_br: Box::new(HirExpr::Int(0)),
                        span: sp(2),
                    }),
                    span: sp(2),
                },
            ],
            sp(2),
        );
        let vars_tup = HirExpr::Tuple(vec![vx_who(), vx_y()], sp(3));
        let spec_e = HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![],
                    span: sp(3),
                },
                HirExpr::BoxAction {
                    action: Box::new(HirExpr::OpCall {
                        op: OpId(5),
                        args: vec![],
                        span: sp(3),
                    }),
                    vars: Box::new(vars_tup.clone()),
                    span: sp(3),
                },
                HirExpr::WeakFairness {
                    vars: Box::new(vars_tup),
                    action: Box::new(HirExpr::OpCall {
                        op: OpId(5),
                        args: vec![],
                        span: sp(3),
                    }),
                    span: sp(3),
                },
            ],
            sp(3),
        );
        let prop_e = HirExpr::Always(
            Box::new(HirExpr::Eventually(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx_y()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(4),
                }),
                sp(4),
            )),
            sp(4),
        );
        Arc::new(CompiledSpec {
            root_module: "SymLive".to_owned(),
            module_names: vec!["SymLive".to_owned()],
            strings: Vec::new(),
            vars: vec![
                VarDecl {
                    id: VarId(0),
                    name: "who".to_owned(),
                    span: sp(1),
                },
                VarDecl {
                    id: VarId(1),
                    name: "y".to_owned(),
                    span: sp(1),
                },
            ],
            constants: vec![
                ConstDecl {
                    id: ConstId(0),
                    name: "Nodes".to_owned(),
                    op_id: OpId(0),
                    span: sp(1),
                },
                ConstDecl {
                    id: ConstId(1),
                    name: "n1".to_owned(),
                    op_id: OpId(1),
                    span: sp(1),
                },
                ConstDecl {
                    id: ConstId(2),
                    name: "n2".to_owned(),
                    op_id: OpId(2),
                    span: sp(1),
                },
            ],
            declared_atoms: vec!["n1".to_owned(), "n2".to_owned()],
            ops: vec![
                OpDef {
                    id: OpId(0),
                    name: "Nodes".to_owned(),
                    module: ModuleId(0),
                    params: vec![],
                    is_recursive: false,
                    level: OpLevel::Constant,
                    span: sp(1),
                    body: OpBody::Constant(ConstId(0)),
                    overridable: true,
                },
                OpDef {
                    id: OpId(1),
                    name: "n1".to_owned(),
                    module: ModuleId(0),
                    params: vec![],
                    is_recursive: false,
                    level: OpLevel::Constant,
                    span: sp(1),
                    body: OpBody::Constant(ConstId(1)),
                    overridable: true,
                },
                OpDef {
                    id: OpId(2),
                    name: "n2".to_owned(),
                    module: ModuleId(0),
                    params: vec![],
                    is_recursive: false,
                    level: OpLevel::Constant,
                    span: sp(1),
                    body: OpBody::Constant(ConstId(2)),
                    overridable: true,
                },
                e2_mk_op(
                    3,
                    "Sym",
                    OpLevel::Constant,
                    HirExpr::Builtin {
                        op: BuiltinOp::Permutations,
                        args: vec![c_nodes()],
                        span: sp(1),
                    },
                ),
                e2_mk_op(4, "Init", OpLevel::State, init_e),
                e2_mk_op(5, "Next", OpLevel::Action, next_e),
                e2_mk_op(6, "Spec", OpLevel::Temporal, spec_e),
                e2_mk_op(7, "Live", OpLevel::Temporal, prop_e),
            ],
            assumes: vec![],
            extern_modules: vec![],
            default_init: None,
            default_next: None,
            default_spec: None,
        })
    };
    let make_cfg = || CfgFile {
        constants: vec![
            ConstBinding::Assign {
                lhs: "Nodes".to_owned(),
                value: CfgValue::Set(vec![
                    CfgValue::ModelValue("n1".to_owned()),
                    CfgValue::ModelValue("n2".to_owned()),
                ]),
                line: 1,
            },
            ConstBinding::Assign {
                lhs: "n1".to_owned(),
                value: CfgValue::ModelValue("n1".to_owned()),
                line: 2,
            },
            ConstBinding::Assign {
                lhs: "n2".to_owned(),
                value: CfgValue::ModelValue("n2".to_owned()),
                line: 3,
            },
        ],
        symmetry: Some("Sym".to_owned()),
        specification: Some("Spec".to_owned()),
        properties: vec!["Live".to_owned()],
        ..CfgFile::default()
    };

    let spec_pass = make_spec(1);
    let ctx_pass = RuntimeContext::new(Arc::clone(&spec_pass), make_cfg(), [], 1).unwrap();
    let eval_pass = HirEvaluator::new(spec_pass);
    let out_pass = run_bfs(&eval_pass, &ctx_pass, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(out_pass, CheckOutcome::Success(_)),
        "SYMMETRY + WF + []<>(y=1) must pass when n1->n2 sets y'=1, got {out_pass:?}"
    );

    let spec_fail = make_spec(0);
    let ctx_fail = RuntimeContext::new(Arc::clone(&spec_fail), make_cfg(), [], 1).unwrap();
    let eval_fail = HirEvaluator::new(spec_fail);
    let out_fail = run_bfs(&eval_fail, &ctx_fail, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(
            out_fail,
            CheckOutcome::Violated(eistla_ir::Violation::Temporal { .. }, _)
        ),
        "SYMMETRY + WF + []<>(y=1) must fail when y' stays 0, got {out_fail:?}"
    );
}

#[test]
fn liveness_scc_cycle_visits_disabled_wf_state() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vars = HirExpr::Tuple(vec![vx.clone()], sp(1));
    // Fair action enabled ONLY when x \in {0, 1}, requires x' = 9 (never taken in graph).
    // State s2 (x = 2) has fair action DISABLED.
    // Graph: s0 -> s1, s1 -> s0, s0 -> s2, s2 -> s0.
    // Property: []<>(x = 1) fails ONLY on cycles passing through s2 (x=2),
    // wait: []<>(x = 9) fails, and with `<>(x = 0) /\ []<>(...)`? Simpler:
    // Property `<>(x = 1) /\ []<>(x = 9)`! `<>(x=1)` is an UNTIL fulfilled at s1,
    // forcing `cycle` in `build_scc_cycle` to enter s1 (`[s0, s1]`), so `cycle.len() > 1`
    // and then our WF `!enabled` visit MUST divert through s2 (`x = 2`) before returning to s0!
    let fair_act = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(vx.clone()),
                rhs: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(0), HirExpr::Int(1)],
                    sp(1),
                )),
                span: sp(1),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp(1))),
                rhs: Box::new(HirExpr::Int(9)),
                span: sp(1),
            },
        ],
        sp(1),
    );
    let prop_e = HirExpr::And(
        vec![
            HirExpr::Eventually(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                }),
                sp(2),
            ),
            HirExpr::Always(
                Box::new(HirExpr::Eventually(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vx),
                        rhs: Box::new(HirExpr::Int(9)),
                        span: sp(2),
                    }),
                    sp(2),
                )),
                sp(2),
            ),
        ],
        sp(2),
    );
    let spec = Arc::new(CompiledSpec {
        root_module: "WfCycle".to_owned(),
        module_names: vec!["WfCycle".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![e2_mk_op(0, "Live", OpLevel::Temporal, prop_e)],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let graph = StateGraph {
        states: vec![
            State(Box::from([Value::Int(0)])),
            State(Box::from([Value::Int(1)])),
            State(Box::from([Value::Int(2)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1, 2], vec![0], vec![0]],
        edge_targets: HashMap::new(),
    };
    let viol = check_liveness(
        &eval,
        &ctx,
        &graph,
        &[(false, vars, fair_act)],
        &[("Live".to_owned(), OpId(0))],
    )
    .unwrap();
    let Some(eistla_ir::Violation::Temporal { trace, .. }) = viol else {
        panic!("expected Temporal violation, got {viol:?}");
    };
    assert!(
        trace.iter().any(|st| st.state.0[0] == Value::Int(2)),
        "WF witness lasso must visit the !enabled state x=2, got {trace:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn runtime_action_solver_recursive_zero_ary_and_unchanged_tla_eq() {
    // 1. Constant-level parameterized op `EqOne(v) == v = 1` called as `EqOne(x')`,
    //    plus Case3 mutual RECURSIVE `[Even, Odd, x0]` and forward 0-ary `RECURSIVE [a, b]`.
    let loc_v = LocalId(0);
    let loc_even = LocalId(1);
    let loc_odd = LocalId(2);
    let loc_n1 = LocalId(3);
    let loc_n2 = LocalId(4);
    let loc_x_zero = LocalId(5);
    let loc_a = LocalId(6);
    let loc_b = LocalId(7);
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let mut eq_one_op = e2_mk_op(
        0,
        "EqOne",
        OpLevel::Constant,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: loc_v,
                span: sp(1),
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(1),
        },
    );
    eq_one_op.params = vec![OpParam {
        local: loc_v,
        name: "v".to_owned(),
        arity: 0,
    }];

    // Case3 LET: Even(n) == IF n=0 THEN 10 ELSE Odd(n-1); Odd(n) == IF n=0 THEN x0 ELSE Even(n-1); x0 == Even(2)
    // Plus PrintT / repeated x0 access in body `Odd(1) + x0 = 20` and forward 0-ary `a == b, b == 7`.
    let let_case3 = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_even,
                name: "Even".to_owned(),
                params: vec![OpParam {
                    local: loc_n1,
                    name: "n".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: loc_n1,
                            span: sp(2),
                        }),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(2),
                    }),
                    then_br: Box::new(HirExpr::Int(10)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_odd,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: loc_n1,
                                span: sp(2),
                            }),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(2),
                        }],
                        span: sp(2),
                    }),
                    span: sp(2),
                },
                span: sp(2),
            },
            LocalOpDef {
                local: loc_odd,
                name: "Odd".to_owned(),
                params: vec![OpParam {
                    local: loc_n2,
                    name: "n".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: loc_n2,
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(3),
                    }),
                    then_br: Box::new(HirExpr::LocalVar {
                        local: loc_x_zero,
                        span: sp(3),
                    }),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: loc_n2,
                                span: sp(3),
                            }),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(3),
                        }],
                        span: sp(3),
                    }),
                    span: sp(3),
                },
                span: sp(3),
            },
            LocalOpDef {
                local: loc_x_zero,
                name: "x0".to_owned(),
                params: vec![],
                body: HirExpr::LocalCall {
                    local: loc_even,
                    args: vec![HirExpr::Int(2)],
                    span: sp(4),
                },
                span: sp(4),
            },
        ],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(HirExpr::LocalCall {
                local: loc_odd,
                args: vec![HirExpr::Int(1)],
                span: sp(5),
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: loc_x_zero,
                span: sp(5),
            }),
            span: sp(5),
        }),
        span: sp(2),
    };
    let let_fwd0 = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_a,
                name: "a".to_owned(),
                params: vec![],
                body: HirExpr::LocalVar {
                    local: loc_b,
                    span: sp(6),
                },
                span: sp(6),
            },
            LocalOpDef {
                local: loc_b,
                name: "b".to_owned(),
                params: vec![],
                body: HirExpr::Int(7),
                span: sp(6),
            },
        ],
        body: Box::new(HirExpr::LocalVar {
            local: loc_a,
            span: sp(6),
        }),
        span: sp(6),
    };
    let init_e = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(7),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vy()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(7),
            },
        ],
        sp(7),
    );
    let let_case3_state = let_case3.clone();
    let next_e = HirExpr::And(
        vec![
            HirExpr::OpCall {
                op: OpId(0),
                args: vec![HirExpr::Prime(Box::new(vx()), sp(8))],
                span: sp(8),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vy()), sp(8))),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(let_case3),
                    rhs: Box::new(let_fwd0),
                    span: sp(8),
                }),
                span: sp(8),
            },
        ],
        sp(8),
    );
    let inv_e = HirExpr::Or(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vy()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(9),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vy()),
                rhs: Box::new(HirExpr::Int(27)),
                span: sp(9),
            },
        ],
        sp(9),
    );

    let spec = Arc::new(CompiledSpec {
        root_module: "ActParamRec".to_owned(),
        module_names: vec!["ActParamRec".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![
            eq_one_op,
            e2_mk_op(1, "Init", OpLevel::State, init_e),
            e2_mk_op(2, "Next", OpLevel::Action, next_e),
            e2_mk_op(3, "Inv", OpLevel::State, inv_e),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["Inv".to_owned()],
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let state_case3 = eval
        .eval_hir(
            &ctx,
            &let_case3_state,
            &[Value::Int(0), Value::Int(0)],
            None,
            false,
        )
        .unwrap();
    assert_eq!(state_case3, Value::Int(20));
    let out = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(out, CheckOutcome::Success(ref st) if st.distinct_states == 2),
        "expected Success with 2 distinct states (y=0, y=27), got {out:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn runtime_unchanged_uses_tla_eq_on_lazy_sets() {
    let nat_union_one = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
        rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(1))),
        span: sp(1),
    };
    let empty_x_nat = HirExpr::Cross(
        vec![
            HirExpr::SetEnum(vec![], sp(2)),
            HirExpr::BuiltinSet(BuiltinSet::Nat),
        ],
        sp(2),
    );
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(3),
    };
    let if_empty_cross = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx.clone()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(3),
        }),
        then_br: Box::new(empty_x_nat),
        else_br: Box::new(HirExpr::SetEnum(vec![], sp(3))),
        span: sp(3),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "UnchLazy".to_owned(),
        module_names: vec!["UnchLazy".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![
            e2_mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "NextErr",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp(1))),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(1),
                        },
                        HirExpr::Unchanged(Box::new(nat_union_one), sp(1)),
                    ],
                    sp(1),
                ),
            ),
            e2_mk_op(
                2,
                "NextOk",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx), sp(3))),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(3),
                        },
                        HirExpr::Unchanged(Box::new(if_empty_cross), sp(3)),
                    ],
                    sp(3),
                ),
            ),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let err_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("NextErr".to_owned()),
        ..CfgFile::default()
    };
    let ctx_err = RuntimeContext::new(Arc::clone(&spec), err_cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let out_err = run_bfs(&eval, &ctx_err, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(
            out_err,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
        ),
        "UNCHANGED (Nat \\cup {{1}}) must error with InfiniteSet / exit 75, got {out_err:?}"
    );

    let ok_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("NextOk".to_owned()),
        ..CfgFile::default()
    };
    let ctx_ok = RuntimeContext::new(spec, ok_cfg, [], 1).unwrap();
    let out_ok = run_bfs(&eval, &ctx_ok, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(out_ok, CheckOutcome::Success(ref st) if st.distinct_states == 2),
        "UNCHANGED (IF x=0 THEN {{}} \\X Nat ELSE {{}}) must pass with 2 distinct states, got {out_ok:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn runtime_action_solver_solves_lazy_let_and_thunk_action_vars() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let loc_q = LocalId(10);
    let loc_p = LocalId(11);
    let apply_act = OpDef {
        id: OpId(0),
        name: "ApplyAct".to_owned(),
        module: ModuleId(0),
        params: vec![OpParam {
            local: loc_q,
            name: "q".to_owned(),
            arity: 0,
        }],
        body: OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                },
                HirExpr::LocalVar {
                    local: loc_q,
                    span: sp(2),
                },
            ],
            sp(2),
        )),
        is_recursive: false,
        overridable: false,
        level: OpLevel::Action,
        span: sp(2),
    };
    let init_op = e2_mk_op(
        1,
        "Init",
        OpLevel::State,
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vy()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
                },
            ],
            sp(1),
        ),
    );
    let next_op = e2_mk_op(
        2,
        "Next",
        OpLevel::Action,
        HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(3),
                        },
                        HirExpr::Let {
                            defs: vec![LocalOpDef {
                                local: loc_p,
                                name: "p".to_owned(),
                                params: Vec::new(),
                                body: HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(HirExpr::Prime(Box::new(vy()), sp(3))),
                                    rhs: Box::new(HirExpr::Int(2)),
                                    span: sp(3),
                                },
                                span: sp(3),
                            }],
                            body: Box::new(HirExpr::And(
                                vec![
                                    HirExpr::BinOp {
                                        op: BinOp::Eq,
                                        lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(3))),
                                        rhs: Box::new(HirExpr::Int(1)),
                                        span: sp(3),
                                    },
                                    HirExpr::LocalVar {
                                        local: loc_p,
                                        span: sp(3),
                                    },
                                ],
                                sp(3),
                            )),
                            span: sp(3),
                        },
                    ],
                    sp(3),
                ),
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(4),
                        },
                        HirExpr::OpCall {
                            op: OpId(0),
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(Box::new(vy()), sp(4))),
                                rhs: Box::new(HirExpr::Int(3)),
                                span: sp(4),
                            }],
                            span: sp(4),
                        },
                    ],
                    sp(4),
                ),
            ],
            sp(3),
        ),
    );
    let spec = Arc::new(CompiledSpec {
        root_module: "LazyActBind".to_owned(),
        module_names: vec!["LazyActBind".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![apply_act, init_op, next_op],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let out = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(out, CheckOutcome::Success(ref st) if st.distinct_states == 3),
        "expected Success with 3 distinct states ((0,0), (1,2), (1,3)), got {out:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn symmetry_liveness_distinguishes_mixed_quotient_edges() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let c_nodes = || HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp(1),
    };
    let n1 = || HirExpr::Const {
        cid: ConstId(1),
        op: OpId(1),
        span: sp(1),
    };
    let p_id = LocalId(0);
    let init_e = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx()),
                rhs: Box::new(n1()),
                span: sp(1),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vy()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(1),
            },
        ],
        sp(1),
    );
    let next_e = HirExpr::Exists {
        binders: vec![eistla_ir::Binder {
            pattern: eistla_ir::BinderPattern::Single(p_id),
            set: Box::new(c_nodes()),
            span: sp(2),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: p_id,
                        span: sp(2),
                    }),
                    span: sp(2),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vy()), sp(2))),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(vy()),
                        span: sp(2),
                    }),
                    span: sp(2),
                },
            ],
            sp(2),
        )),
        span: sp(2),
    };
    let vars = HirExpr::Tuple(vec![vx(), vy()], sp(3));
    let spec_e = HirExpr::And(
        vec![
            HirExpr::OpCall {
                op: OpId(3),
                args: vec![],
                span: sp(3),
            },
            HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![],
                    span: sp(3),
                }),
                vars: Box::new(vars.clone()),
                span: sp(3),
            },
            HirExpr::WeakFairness {
                vars: Box::new(vars.clone()),
                action: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![],
                    span: sp(3),
                }),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let prop_e = HirExpr::Always(
        Box::new(HirExpr::Eventually(
            Box::new(HirExpr::Not(
                Box::new(HirExpr::BoxAction {
                    action: Box::new(HirExpr::Not(
                        Box::new(HirExpr::BinOp {
                            op: BinOp::Neq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(4))),
                            rhs: Box::new(vx()),
                            span: sp(4),
                        }),
                        sp(4),
                    )),
                    vars: Box::new(vars),
                    span: sp(4),
                }),
                sp(4),
            )),
            sp(4),
        )),
        sp(4),
    );
    let sym_e = HirExpr::Builtin {
        op: BuiltinOp::Permutations,
        args: vec![c_nodes()],
        span: sp(1),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "SymXchg".to_owned(),
        module_names: vec!["SymXchg".to_owned()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                op_id: OpId(0),
                name: "Nodes".to_owned(),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                op_id: OpId(1),
                name: "n1".to_owned(),
                span: sp(1),
            },
        ],
        declared_atoms: vec!["n1".to_owned(), "n2".to_owned()],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Nodes".to_owned(),
                module: ModuleId(0),
                params: vec![],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
            OpDef {
                id: OpId(1),
                name: "n1".to_owned(),
                module: ModuleId(0),
                params: vec![],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(1)),
                overridable: true,
            },
            e2_mk_op(2, "Sym", OpLevel::Constant, sym_e),
            e2_mk_op(3, "Init", OpLevel::State, init_e),
            e2_mk_op(4, "Next", OpLevel::Action, next_e),
            e2_mk_op(5, "Spec", OpLevel::Temporal, spec_e),
            e2_mk_op(6, "Live", OpLevel::Temporal, prop_e),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg = CfgFile {
        constants: vec![
            ConstBinding::Assign {
                lhs: "Nodes".to_owned(),
                value: CfgValue::Set(vec![
                    CfgValue::ModelValue("n1".to_owned()),
                    CfgValue::ModelValue("n2".to_owned()),
                ]),
                line: 1,
            },
            ConstBinding::Assign {
                lhs: "n1".to_owned(),
                value: CfgValue::ModelValue("n1".to_owned()),
                line: 2,
            },
        ],
        symmetry: Some("Sym".to_owned()),
        specification: Some("Spec".to_owned()),
        properties: vec!["Live".to_owned()],
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let out = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
    assert!(
        matches!(
            out,
            CheckOutcome::Violated(eistla_ir::Violation::Temporal { .. }, _)
        ),
        "SYMMETRY + WF + []<>(<<x' # x>>_v) must find stuttering-x cycle n1,0 -> n1,1 -> n1,0, got {out:?}"
    );
}

#[test]
fn liveness_scc_cycle_detours_from_wf_enabled_entry_to_disabled_state() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vars = HirExpr::Tuple(vec![vx.clone()], sp(1));
    let fair_act = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(vx.clone()),
                rhs: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(0), HirExpr::Int(1)],
                    sp(1),
                )),
                span: sp(1),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp(1))),
                rhs: Box::new(HirExpr::Int(99)),
                span: sp(1),
            },
        ],
        sp(1),
    );
    let prop_e = HirExpr::Always(
        Box::new(HirExpr::Eventually(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx),
                rhs: Box::new(HirExpr::Int(99)),
                span: sp(2),
            }),
            sp(2),
        )),
        sp(2),
    );
    let spec = Arc::new(CompiledSpec {
        root_module: "WfDetour".to_owned(),
        module_names: vec!["WfDetour".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![e2_mk_op(0, "Live", OpLevel::Temporal, prop_e)],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    // s0(9)->s1(0); adj[s1]=[s2(2),s3(1)] so s3(x=1, WF-enabled) is popped first as SCC entry,
    // forcing build_scc_cycle to detour through WF-disabled s2(x=2).
    let graph = StateGraph {
        states: vec![
            State(Box::from([Value::Int(9)])),
            State(Box::from([Value::Int(0)])),
            State(Box::from([Value::Int(2)])),
            State(Box::from([Value::Int(1)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1], vec![2, 3], vec![1], vec![1]],
        edge_targets: HashMap::new(),
    };
    let viol = check_liveness(
        &eval,
        &ctx,
        &graph,
        &[(false, vars, fair_act)],
        &[("Live".to_owned(), OpId(0))],
    )
    .unwrap();
    let Some(eistla_ir::Violation::Temporal {
        trace,
        loop_start: Some(ls),
        ..
    }) = viol
    else {
        panic!("expected Temporal violation, got {viol:?}");
    };
    assert_eq!(trace[ls].state.0[0], Value::Int(1));
    assert!(
        trace.iter().any(|st| st.state.0[0] == Value::Int(2)),
        "must detour from WF-enabled entry to !enabled state x=2: {trace:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn liveness_scc_cycle_short_circuits_when_entry_is_wf_disabled() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vars = HirExpr::Tuple(vec![vx.clone()], sp(1));
    let mk_wf = |enabled_vals: &[i64]| {
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::SetEnum(
                        enabled_vals.iter().copied().map(HirExpr::Int).collect(),
                        sp(1),
                    )),
                    span: sp(1),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp(1))),
                    rhs: Box::new(HirExpr::Int(99)),
                    span: sp(1),
                },
            ],
            sp(1),
        )
    };
    let wf0 = mk_wf(&[1, 3]);
    let wf1 = mk_wf(&[1, 2, 4]);
    let prop_e = HirExpr::And(
        vec![
            HirExpr::Eventually(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                }),
                sp(2),
            ),
            HirExpr::Always(
                Box::new(HirExpr::Eventually(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(vx),
                        rhs: Box::new(HirExpr::Int(99)),
                        span: sp(2),
                    }),
                    sp(2),
                )),
                sp(2),
            ),
        ],
        sp(2),
    );
    let spec = Arc::new(CompiledSpec {
        root_module: "WfShort".to_owned(),
        module_names: vec!["WfShort".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![e2_mk_op(0, "Live", OpLevel::Temporal, prop_e)],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    // s0(9)->s1(1); adj[s1]=[s3(3), s4(4), s2(2)] so s2(x=2, !enabled for wf0) is SCC entry.
    // Until <>(x=1) moves cycle to [s2, s1]. `has_disabled` skips wf0 so wf1 goes directly to s3
    // without touching s4(x=4).
    let graph = StateGraph {
        states: vec![
            State(Box::from([Value::Int(9)])),
            State(Box::from([Value::Int(1)])),
            State(Box::from([Value::Int(2)])),
            State(Box::from([Value::Int(3)])),
            State(Box::from([Value::Int(4)])),
        ],
        init_indices: vec![0],
        adj: vec![vec![1], vec![3, 4, 2], vec![1], vec![1], vec![1]],
        edge_targets: HashMap::new(),
    };
    let viol = check_liveness(
        &eval,
        &ctx,
        &graph,
        &[(false, vars.clone(), wf0), (false, vars, wf1)],
        &[("Live".to_owned(), OpId(0))],
    )
    .unwrap();
    let Some(eistla_ir::Violation::Temporal {
        trace,
        loop_start: Some(ls),
        ..
    }) = viol
    else {
        panic!("expected Temporal violation, got {viol:?}");
    };
    assert_eq!(trace[ls].state.0[0], Value::Int(2));
    assert!(trace.iter().any(|st| st.state.0[0] == Value::Int(3)));
    assert!(
        trace.iter().all(|st| st.state.0[0] != Value::Int(4)),
        "cycle already visited !enabled wf0 entry x=2 and must not detour to x=4: {trace:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn runtime_apply_unchanged_checks_tla_eq_when_already_bound_and_zero_ary_self_cycle() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let empty_x_nat = HirExpr::Cross(
        vec![
            HirExpr::SetEnum(vec![], sp(1)),
            HirExpr::BuiltinSet(BuiltinSet::Nat),
        ],
        sp(1),
    );
    let nat_u_one = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
        rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(1))),
        span: sp(1),
    };
    let self_cycle_let = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(0),
            name: "a".to_owned(),
            params: Vec::new(),
            body: HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(5),
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(5),
            },
            span: sp(5),
        }],
        body: Box::new(HirExpr::LocalVar {
            local: LocalId(0),
            span: sp(5),
        }),
        span: sp(5),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "UnchBound".to_owned(),
        module_names: vec!["UnchBound".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![
            e2_mk_op(
                0,
                "InitOk",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(empty_x_nat),
                    span: sp(1),
                },
            ),
            e2_mk_op(
                1,
                "NextOk",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                            rhs: Box::new(HirExpr::SetEnum(vec![], sp(2))),
                            span: sp(2),
                        },
                        HirExpr::Unchanged(Box::new(vx()), sp(2)),
                    ],
                    sp(2),
                ),
            ),
            e2_mk_op(
                2,
                "InitErr",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx()),
                    rhs: Box::new(nat_u_one),
                    span: sp(3),
                },
            ),
            e2_mk_op(
                3,
                "NextErr",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(4))),
                            rhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                            span: sp(4),
                        },
                        HirExpr::Unchanged(Box::new(vx()), sp(4)),
                    ],
                    sp(4),
                ),
            ),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let mut cfg_ok = CfgFile {
        init: Some("InitOk".to_owned()),
        next: Some("NextOk".to_owned()),
        ..CfgFile::default()
    };
    let ctx_ok = RuntimeContext::new(Arc::clone(&spec), cfg_ok.clone(), [], 1).unwrap();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let mut run_cfg = default_run_cfg(RunMode::Check);
    run_cfg.check_deadlock = true;
    let out_ok = run_bfs(&eval, &ctx_ok, &run_cfg);
    assert!(
        matches!(
            out_ok,
            CheckOutcome::Success(ref st) if st.distinct_states == 1 && st.states_generated == 2
        ),
        "x'={{}} /\\ UNCHANGED x on x={{}} \\X Nat must succeed (1 distinct / 2 generated states), got {out_ok:?}"
    );
    cfg_ok.init = Some("InitErr".to_owned());
    cfg_ok.next = Some("NextErr".to_owned());
    let ctx_err = RuntimeContext::new(spec, cfg_ok, [], 1).unwrap();
    let out_err = run_bfs(&eval, &ctx_err, &run_cfg);
    assert!(
        matches!(
            out_err,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
        ),
        "x'=Nat /\\ UNCHANGED x on x=(Nat \\cup {{1}}) must error with exit 75, got {out_err:?}"
    );
    let cyc_err = eval
        .eval_hir(&ctx_err, &self_cycle_let, &[Value::Int(0)], None, false)
        .unwrap_err();
    assert!(
        cyc_err.message().contains("recursion depth"),
        "expected recursion depth error for 0-ary self-cycle LET, got {}",
        cyc_err.message()
    );
}

fn run_zero_ary_act_case(next_body: HirExpr) -> CheckOutcome {
    let init_e = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(1),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "ActZeroAryLet".to_owned(),
        module_names: vec!["ActZeroAryLet".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops: vec![
            e2_mk_op(0, "Init", OpLevel::State, init_e),
            e2_mk_op(1, "Next", OpLevel::Action, next_body),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let eval = HirEvaluator::new(spec);
    let mut run_cfg = default_run_cfg(RunMode::Check);
    run_cfg.check_deadlock = false;
    run_bfs(&eval, &ctx, &run_cfg)
}

#[test]
fn runtime_action_zero_ary_cycle_and_non_cyclic_cps_reuse() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let out_cyc = run_zero_ary_act_case(HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(0),
            name: "a".to_owned(),
            params: Vec::new(),
            body: HirExpr::LocalVar {
                local: LocalId(0),
                span: sp(2),
            },
            span: sp(2),
        }],
        body: Box::new(HirExpr::LocalVar {
            local: LocalId(0),
            span: sp(2),
        }),
        span: sp(2),
    });
    assert!(
        matches!(
            out_cyc,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
        ),
        "cyclic 0-ary LET a == a in Next must fail cleanly with EvalFailure (75), got {out_cyc:?}"
    );

    let out_ok = run_zero_ary_act_case(HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(1),
            name: "p".to_owned(),
            params: Vec::new(),
            body: HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx), sp(3))),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(3),
            },
            span: sp(3),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::LocalVar {
                    local: LocalId(1),
                    span: sp(3),
                },
                HirExpr::LocalVar {
                    local: LocalId(1),
                    span: sp(3),
                },
            ],
            sp(3),
        )),
        span: sp(3),
    });
    assert!(
        matches!(out_ok, CheckOutcome::Success(ref st) if st.distinct_states == 2),
        "non-cyclic 0-ary LET p == (x' = 1) IN p /\\ p must succeed with 2 distinct states, got {out_ok:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn constraint_and_action_constraint_precedence_all_engines() {
    use crate::fast_bfs::run_fast_bfs;

    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp(1));
    let spec = Arc::new(CompiledSpec {
        root_module: "ConstraintPrecedence".to_owned(),
        module_names: vec!["ConstraintPrecedence".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            // 0: InitZero == x = 0
            e2_mk_op(
                0,
                "InitZero",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                },
            ),
            // 1: InitSet == x \in {0, 5}
            e2_mk_op(
                1,
                "InitSet",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(0), HirExpr::Int(5)],
                        sp(3),
                    )),
                    span: sp(3),
                },
            ),
            // 2: NextSingleJump == x = 0 /\ x' \in {1, 5}
            e2_mk_op(
                2,
                "NextSingleJump",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        },
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(vxp.clone()),
                            rhs: Box::new(HirExpr::SetEnum(
                                vec![HirExpr::Int(1), HirExpr::Int(5)],
                                sp(4),
                            )),
                            span: sp(4),
                        },
                    ],
                    sp(4),
                ),
            ),
            // 3: NextOnlyPruned == x' = 5
            e2_mk_op(
                3,
                "NextOnlyPruned",
                OpLevel::Action,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp.clone()),
                    rhs: Box::new(HirExpr::Int(5)),
                    span: sp(5),
                },
            ),
            // 4: NextDeadlock == FALSE
            e2_mk_op(4, "NextDeadlock", OpLevel::Action, HirExpr::Bool(false)),
            // 5: ConstrLe2 == x <= 2
            e2_mk_op(
                5,
                "ConstrLe2",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(6),
                },
            ),
            // 6: ActConstrLe2 == x' <= 2
            e2_mk_op(
                6,
                "ActConstrLe2",
                OpLevel::Action,
                HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(vxp.clone()),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(7),
                },
            ),
            // 7: InvLt5 == x < 5
            e2_mk_op(
                7,
                "InvLt5",
                OpLevel::State,
                HirExpr::BinOp {
                    op: BinOp::Lt,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(5)),
                    span: sp(8),
                },
            ),
            // 8: PropLe2 == [][x' <= 2]_x
            e2_mk_op(
                8,
                "PropLe2",
                OpLevel::Temporal,
                HirExpr::BoxAction {
                    action: Box::new(HirExpr::BinOp {
                        op: BinOp::Le,
                        lhs: Box::new(vxp),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(9),
                    }),
                    vars: Box::new(vx),
                    span: sp(9),
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });

    let eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };

    let run_all = |cfg: CfgFile, check_deadlock: bool| -> [CheckOutcome; 4] {
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("ctx");
        let r1 = RunConfig {
            workers: 1,
            check_deadlock,
            ..default_run_cfg(RunMode::Check)
        };
        let r4 = RunConfig {
            workers: 4,
            check_deadlock,
            ..default_run_cfg(RunMode::Check)
        };
        let rsim = RunConfig {
            workers: 1,
            check_deadlock,
            seed: 1,
            ..default_run_cfg(RunMode::Simulate {
                traces: 2,
                depth: 4,
            })
        };
        [
            run_bfs(&eval, &ctx, &r1),
            run_fast_bfs(&eval, &bridge, &ctx, &r1),
            run_fast_bfs(&eval, &bridge, &ctx, &r4),
            run_simulate(&eval, &ctx, &rsim),
        ]
    };

    // 1. init_constr_inv: InitSet pruned x=5 by ConstrLe2 still violates InvLt5.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitSet".to_owned()),
            next: Some("NextDeadlock".to_owned()),
            constraints: vec!["ConstrLe2".to_owned()],
            invariants: vec!["InvLt5".to_owned()],
            ..CfgFile::default()
        },
        false,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    eistla_ir::Violation::Invariant {
                        name,
                        in_init: true,
                        trace,
                    },
                    _
                ) if name == "InvLt5" && trace.len() == 1 && trace[0].state.0[0] == Value::Int(5)
            ),
            "engine {ei} failed init_constr_inv: {out:?}"
        );
    }

    // 2. state_constr_inv: Next x'=5 pruned by ConstrLe2 still violates InvLt5.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitZero".to_owned()),
            next: Some("NextSingleJump".to_owned()),
            constraints: vec!["ConstrLe2".to_owned()],
            invariants: vec!["InvLt5".to_owned()],
            ..CfgFile::default()
        },
        false,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    eistla_ir::Violation::Invariant {
                        name,
                        in_init: false,
                        trace,
                    },
                    _
                ) if name == "InvLt5" && trace.last().unwrap().state.0[0] == Value::Int(5)
            ),
            "engine {ei} failed state_constr_inv: {out:?}"
        );
    }

    // 3. act_constr_prop: Next x'=5 pruned by ActConstrLe2 still violates PropLe2.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitZero".to_owned()),
            next: Some("NextSingleJump".to_owned()),
            action_constraints: vec!["ActConstrLe2".to_owned()],
            properties: vec!["PropLe2".to_owned()],
            ..CfgFile::default()
        },
        false,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    eistla_ir::Violation::ActionProperty {
                        label,
                        in_init: false,
                        trace,
                        ..
                    },
                    _
                ) if label == "PropLe2" && trace.last().unwrap().state.0[0] == Value::Int(5)
            ),
            "engine {ei} failed act_constr_prop: {out:?}"
        );
    }

    // 4. act_constr_inv: Next x'=5 pruned by ActConstrLe2 still violates InvLt5.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitZero".to_owned()),
            next: Some("NextSingleJump".to_owned()),
            action_constraints: vec!["ActConstrLe2".to_owned()],
            invariants: vec!["InvLt5".to_owned()],
            ..CfgFile::default()
        },
        false,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    eistla_ir::Violation::Invariant {
                        name,
                        in_init: false,
                        trace,
                    },
                    _
                ) if name == "InvLt5" && trace.last().unwrap().state.0[0] == Value::Int(5)
            ),
            "engine {ei} failed act_constr_inv: {out:?}"
        );
    }

    // 5a. act_constr_no_deadlock: NextOnlyPruned generates x'=5, ActConstrLe2 prunes all -> Success.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitZero".to_owned()),
            next: Some("NextOnlyPruned".to_owned()),
            action_constraints: vec!["ActConstrLe2".to_owned()],
            ..CfgFile::default()
        },
        true,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(out, CheckOutcome::Success(_)),
            "engine {ei} must not report false Deadlock when ACTION_CONSTRAINT prunes all: {out:?}"
        );
    }

    // 5b. Genuine 0-successor Deadlock still triggers across all 4 engines.
    for (ei, out) in run_all(
        CfgFile {
            init: Some("InitZero".to_owned()),
            next: Some("NextDeadlock".to_owned()),
            action_constraints: vec!["ActConstrLe2".to_owned()],
            ..CfgFile::default()
        },
        true,
    )
    .iter()
    .enumerate()
    {
        assert!(
            matches!(out, CheckOutcome::Violated(eistla_ir::Violation::Deadlock { trace }, _) if trace.len() == 1),
            "engine {ei} must report Deadlock on 0 raw transitions: {out:?}"
        );
    }
}

#[test]
fn choose_over_infinite_nat_int_returns_infinite_set() {
    use crate::fast_ctx::FastEvalCtx;
    use eistla_ir::{AVal, Bump};

    let spec = Arc::new(CompiledSpec {
        root_module: "InfiniteChoose".to_owned(),
        module_names: vec!["InfiniteChoose".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: Vec::new(),
        ops: Vec::new(),
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).expect("ctx");
    let eval = HirEvaluator::new(spec);
    let fast_ctx = FastEvalCtx::new(&ctx, &[]).expect("fast ctx");
    let bump = Bump::new();

    for (bset, target) in [(BuiltinSet::Nat, 5i64), (BuiltinSet::Int, -2i64)] {
        let n_id = LocalId(0);
        let choose_expr = HirExpr::Choose {
            binder: Binder {
                pattern: BinderPattern::Single(n_id),
                set: Box::new(HirExpr::BuiltinSet(bset)),
                span: sp(1),
            },
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::LocalVar {
                    local: n_id,
                    span: sp(1),
                }),
                rhs: Box::new(HirExpr::Int(target)),
                span: sp(1),
            }),
            span: sp(1),
        };
        let hir_err = eval
            .eval_hir(&ctx, &choose_expr, &[], None, false)
            .expect_err("HirEvaluator CHOOSE over infinite set must error");
        assert!(
            matches!(hir_err.kind, EvalErrorKind::InfiniteSet { .. }),
            "expected InfiniteSet from HirEvaluator for {bset:?}, got {hir_err:?}"
        );

        let aset = AVal::make_builtin_set(bset, &bump);
        let fast_err = fast_ctx
            .choose(aset, &bump, sp(1), |cand| Ok(cand.as_int(sp(1))? == target))
            .expect_err("FastEvalCtx::choose over infinite set must error");
        assert!(
            matches!(fast_err.kind, EvalErrorKind::InfiniteSet { .. }),
            "expected InfiniteSet from FastEvalCtx::choose for {bset:?}, got {fast_err:?}"
        );
    }
}

#[test]
fn select_seq_and_sort_seq_reject_bad_arity_on_empty_seq() {
    let p_a = LocalId(0);
    let p_b = LocalId(1);
    let p_c = LocalId(2);
    let spec = Arc::new(CompiledSpec {
        root_module: "SeqArity".to_owned(),
        module_names: vec!["SeqArity".to_owned()],
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        constants: Vec::new(),
        vars: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "TwoArg".to_owned(),
                module: ModuleId(0),
                params: vec![
                    OpParam {
                        local: p_a,
                        name: "a".to_owned(),
                        arity: 0,
                    },
                    OpParam {
                        local: p_b,
                        name: "b".to_owned(),
                        arity: 0,
                    },
                ],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Expr(HirExpr::Bool(true)),
                overridable: false,
            },
            OpDef {
                id: OpId(1),
                name: "OneArg".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: p_c,
                    name: "c".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Expr(HirExpr::Bool(true)),
                overridable: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).expect("ctx");
    let eval = HirEvaluator::new(spec);
    let empty_seq = HirExpr::Tuple(Vec::new(), sp(3));

    for (builtin, op_id, lambda_params) in [
        (BuiltinOp::SelectSeq, OpId(0), vec![p_a, p_b]),
        (BuiltinOp::SortSeq, OpId(1), vec![p_c]),
    ] {
        for cb in [
            HirExpr::OpRef {
                op: op_id,
                span: sp(3),
            },
            HirExpr::Lambda {
                params: lambda_params,
                body: Box::new(HirExpr::Bool(true)),
                span: sp(3),
            },
        ] {
            let expr = HirExpr::Builtin {
                op: builtin,
                args: vec![empty_seq.clone(), cb],
                span: sp(3),
            };
            let err = eval
                .eval_hir(&ctx, &expr, &[], None, false)
                .expect_err("bad arity callback on <<>> must fail");
            assert!(
                matches!(err.kind, EvalErrorKind::TypeError { .. }),
                "{builtin:?}: {err:?}"
            );
        }
    }
}

#[test]
fn resolve_spec_directives_rejects_alias() {
    let spec = CompiledSpec {
        root_module: "AliasMod".to_owned(),
        module_names: vec!["AliasMod".to_owned()],
        strings: Vec::new(),
        vars: Vec::new(),
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            e2_mk_op(0, "Init", OpLevel::State, HirExpr::Bool(true)),
            e2_mk_op(1, "Next", OpLevel::Action, HirExpr::Bool(true)),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    };
    let cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        alias: Some("MyAlias".to_owned()),
        ..CfgFile::default()
    };
    let Err(err) = crate::eval::resolve_spec_directives(&spec, &cfg, &|id| id) else {
        panic!("ALIAS directive must be rejected cleanly");
    };
    assert!(
        err.contains("ALIAS"),
        "expected ALIAS error message, got {err}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn symmetry_liveness_edge_atom_uses_unpermuted_target_states() {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let c_s = || HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp(1),
    };
    let c_p1 = || HirExpr::Const {
        cid: ConstId(1),
        op: OpId(1),
        span: sp(1),
    };
    let sym_e = HirExpr::Builtin {
        op: BuiltinOp::Permutations,
        args: vec![c_s()],
        span: sp(1),
    };
    let init_e = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(vx()),
        rhs: Box::new(c_p1()),
        span: sp(1),
    };
    let flip_e = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                rhs: Box::new(c_s()),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Neq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx()), sp(2))),
                rhs: Box::new(vx()),
                span: sp(2),
            },
        ],
        sp(2),
    );
    let spec_e = HirExpr::And(
        vec![
            HirExpr::OpCall {
                op: OpId(3),
                args: vec![],
                span: sp(3),
            },
            HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![],
                    span: sp(3),
                }),
                vars: Box::new(vx()),
                span: sp(3),
            },
            HirExpr::WeakFairness {
                vars: Box::new(vx()),
                action: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![],
                    span: sp(3),
                }),
                span: sp(3),
            },
        ],
        sp(3),
    );
    let prop_angle = HirExpr::Always(
        Box::new(HirExpr::Not(
            Box::new(HirExpr::BoxAction {
                action: Box::new(HirExpr::Not(
                    Box::new(HirExpr::OpCall {
                        op: OpId(4),
                        args: vec![],
                        span: sp(4),
                    }),
                    sp(4),
                )),
                vars: Box::new(vx()),
                span: sp(4),
            }),
            sp(4),
        )),
        sp(4),
    );
    let prop_wf = HirExpr::WeakFairness {
        vars: Box::new(vx()),
        action: Box::new(HirExpr::OpCall {
            op: OpId(4),
            args: vec![],
            span: sp(5),
        }),
        span: sp(5),
    };
    let spec = Arc::new(CompiledSpec {
        root_module: "SymEdgeAtom".to_owned(),
        module_names: vec!["SymEdgeAtom".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                op_id: OpId(0),
                name: "S".to_owned(),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                op_id: OpId(1),
                name: "p1".to_owned(),
                span: sp(1),
            },
        ],
        declared_atoms: vec!["p1".to_owned(), "p2".to_owned()],
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "S".to_owned(),
                module: ModuleId(0),
                params: vec![],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(0)),
                overridable: true,
            },
            OpDef {
                id: OpId(1),
                name: "p1".to_owned(),
                module: ModuleId(0),
                params: vec![],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(1),
                body: OpBody::Constant(ConstId(1)),
                overridable: true,
            },
            e2_mk_op(2, "Sym", OpLevel::Constant, sym_e),
            e2_mk_op(3, "Init", OpLevel::State, init_e),
            e2_mk_op(4, "Flip", OpLevel::Action, flip_e),
            e2_mk_op(5, "Spec", OpLevel::Temporal, spec_e),
            e2_mk_op(6, "PropAngle", OpLevel::Temporal, prop_angle),
            e2_mk_op(7, "PropWf", OpLevel::Temporal, prop_wf),
        ],
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    for prop_name in ["PropAngle", "PropWf"] {
        let cfg = CfgFile {
            constants: vec![
                ConstBinding::Assign {
                    lhs: "S".to_owned(),
                    value: CfgValue::Set(vec![
                        CfgValue::ModelValue("p1".to_owned()),
                        CfgValue::ModelValue("p2".to_owned()),
                    ]),
                    line: 1,
                },
                ConstBinding::Assign {
                    lhs: "p1".to_owned(),
                    value: CfgValue::ModelValue("p1".to_owned()),
                    line: 2,
                },
            ],
            symmetry: Some("Sym".to_owned()),
            specification: Some("Spec".to_owned()),
            properties: vec![prop_name.to_owned()],
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let out = run_bfs(&eval, &ctx, &default_run_cfg(RunMode::Check));
        assert!(
            matches!(out, CheckOutcome::Success(_)),
            "SYMMETRY EdgeAtom property {prop_name} must pass using unpermuted edge targets, got {out:?}"
        );
    }
}

fn r10_single_var_spec(mod_name: &str, strings: Vec<String>, ops: Vec<OpDef>) -> Arc<CompiledSpec> {
    Arc::new(CompiledSpec {
        root_module: mod_name.to_owned(),
        module_names: vec![mod_name.to_owned()],
        strings,
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: vec![],
        declared_atoms: vec![],
        ops,
        assumes: vec![],
        extern_modules: vec![],
        default_init: None,
        default_next: None,
        default_spec: None,
    })
}

fn r10_eq(lhs: HirExpr, rhs: HirExpr) -> HirExpr {
    HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(1),
    }
}

fn build_round10_sf_sub_scc_spec() -> Arc<CompiledSpec> {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));
    let next_in = |vals: &[i64]| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(vxp()),
        rhs: Box::new(HirExpr::SetEnum(
            vals.iter().copied().map(HirExpr::Int).collect(),
            sp(2),
        )),
        span: sp(2),
    };
    let next_e = HirExpr::Or(
        vec![
            HirExpr::And(vec![r10_eq(vx(), HirExpr::Int(0)), next_in(&[1, 2])], sp(2)),
            HirExpr::And(
                vec![
                    r10_eq(vx(), HirExpr::Int(1)),
                    r10_eq(vxp(), HirExpr::Int(0)),
                ],
                sp(2),
            ),
            HirExpr::And(vec![r10_eq(vx(), HirExpr::Int(2)), next_in(&[0, 3])], sp(2)),
            HirExpr::And(
                vec![
                    r10_eq(vx(), HirExpr::Int(3)),
                    r10_eq(vxp(), HirExpr::Int(3)),
                ],
                sp(2),
            ),
        ],
        sp(2),
    );
    let spec_e = HirExpr::And(
        vec![
            HirExpr::OpCall {
                op: OpId(0),
                args: vec![],
                span: sp(4),
            },
            HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![],
                    span: sp(4),
                }),
                vars: Box::new(vx()),
                span: sp(4),
            },
            HirExpr::StrongFairness {
                vars: Box::new(vx()),
                action: Box::new(HirExpr::OpCall {
                    op: OpId(2),
                    args: vec![],
                    span: sp(4),
                }),
                span: sp(4),
            },
        ],
        sp(4),
    );
    r10_single_var_spec(
        "SfSubScc",
        vec![],
        vec![
            e2_mk_op(0, "Init", OpLevel::State, r10_eq(vx(), HirExpr::Int(0))),
            e2_mk_op(1, "Next", OpLevel::Action, next_e),
            e2_mk_op(
                2,
                "BAct",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        r10_eq(vx(), HirExpr::Int(2)),
                        r10_eq(vxp(), HirExpr::Int(3)),
                    ],
                    sp(3),
                ),
            ),
            e2_mk_op(3, "Spec", OpLevel::Temporal, spec_e),
            e2_mk_op(
                4,
                "Prop",
                OpLevel::Temporal,
                HirExpr::Eventually(Box::new(r10_eq(vx(), HirExpr::Int(3))), sp(5)),
            ),
        ],
    )
}

#[test]
fn round10_sf_sub_scc_pruning_kills_mutation() {
    let spec = build_round10_sf_sub_scc_spec();
    let cfg = CfgFile {
        specification: Some("Spec".to_owned()),
        properties: vec!["Prop".to_owned()],
        ..CfgFile::default()
    };
    let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
    let out = run_bfs(
        &HirEvaluator::new(spec),
        &ctx,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(
            out,
            CheckOutcome::Violated(eistla_ir::Violation::Temporal { .. }, _)
        ),
        "SF sub-SCC pruning must detect 0<->1 lasso violating <>(x=3), got {out:?}"
    );
}

fn build_round10_ltl_let_spec() -> Arc<CompiledSpec> {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp(2),
    };
    let param = |id: u16, name: &str| OpParam {
        local: LocalId(id),
        name: name.to_owned(),
        arity: 0,
    };
    let ldef = |id: u16, name: &str, params: Vec<OpParam>, body: HirExpr| LocalOpDef {
        local: LocalId(id),
        name: name.to_owned(),
        params,
        body,
        span: sp(2),
    };
    r10_single_var_spec(
        "LtlLet",
        vec![],
        vec![
            e2_mk_op(0, "Init", OpLevel::State, r10_eq(vx(), HirExpr::Int(0))),
            e2_mk_op(1, "Next", OpLevel::Action, r10_eq(vxp(), HirExpr::Int(1))),
            e2_mk_op(
                2,
                "PropParamOk",
                OpLevel::Temporal,
                HirExpr::Let {
                    defs: vec![ldef(
                        1,
                        "LocalP",
                        vec![param(2, "v")],
                        HirExpr::Always(
                            Box::new(HirExpr::BinOp {
                                op: BinOp::In,
                                lhs: Box::new(vx()),
                                rhs: Box::new(HirExpr::SetEnum(
                                    vec![HirExpr::Int(0), lv(2)],
                                    sp(2),
                                )),
                                span: sp(2),
                            }),
                            sp(2),
                        ),
                    )],
                    body: Box::new(HirExpr::LocalCall {
                        local: LocalId(1),
                        args: vec![HirExpr::Int(1)],
                        span: sp(2),
                    }),
                    span: sp(2),
                },
            ),
            e2_mk_op(
                3,
                "PropStateFail",
                OpLevel::Temporal,
                HirExpr::Let {
                    defs: vec![ldef(3, "p", vec![], r10_eq(vx(), HirExpr::Int(0)))],
                    body: Box::new(HirExpr::Always(
                        Box::new(HirExpr::Eventually(Box::new(lv(3)), sp(3))),
                        sp(3),
                    )),
                    span: sp(3),
                },
            ),
            e2_mk_op(
                4,
                "PropHoFail",
                OpLevel::Temporal,
                HirExpr::Let {
                    defs: vec![ldef(
                        4,
                        "F",
                        vec![param(5, "q")],
                        HirExpr::Always(
                            Box::new(HirExpr::Eventually(Box::new(lv(5)), sp(4))),
                            sp(4),
                        ),
                    )],
                    body: Box::new(HirExpr::LocalCall {
                        local: LocalId(4),
                        args: vec![r10_eq(vx(), HirExpr::Int(0))],
                        span: sp(4),
                    }),
                    span: sp(4),
                },
            ),
        ],
    )
}

#[test]
fn round10_ltl_let_bindings_state_param_and_higher_order() {
    let spec = build_round10_ltl_let_spec();
    let ctx_ok = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec!["PropParamOk".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_bfs(
            &HirEvaluator::new(Arc::clone(&spec)),
            &ctx_ok,
            &default_run_cfg(RunMode::Check)
        ),
        CheckOutcome::Success(_)
    ));

    for prop in ["PropStateFail", "PropHoFail"] {
        let ctx_fail = RuntimeContext::new(
            Arc::clone(&spec),
            CfgFile {
                init: Some("Init".to_owned()),
                next: Some("Next".to_owned()),
                properties: vec![prop.to_owned()],
                ..CfgFile::default()
            },
            [],
            1,
        )
        .unwrap();
        let out = run_bfs(
            &HirEvaluator::new(Arc::clone(&spec)),
            &ctx_fail,
            &default_run_cfg(RunMode::Check),
        );
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(eistla_ir::Violation::Temporal { .. }, _)
            ),
            "{prop} must detect temporal counterexample, got {out:?}"
        );
    }
}

fn build_round10_runtime_spec() -> Arc<CompiledSpec> {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));
    let lv10 = HirExpr::LocalVar {
        local: LocalId(10),
        span: sp(3),
    };
    let r_eq_r = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(10),
            name: "r".to_owned(),
            params: vec![],
            body: HirExpr::Builtin {
                op: BuiltinOp::RandomElement,
                args: vec![HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(1_000_000)),
                    span: sp(3),
                }],
                span: sp(3),
            },
            span: sp(3),
        }],
        body: Box::new(r10_eq(lv10.clone(), lv10)),
        span: sp(3),
    };
    r10_single_var_spec(
        "R10Rt",
        vec!["BOOM".to_owned()],
        vec![
            e2_mk_op(0, "Init", OpLevel::State, r10_eq(vx(), HirExpr::Int(0))),
            e2_mk_op(
                1,
                "InitRandLet",
                OpLevel::State,
                HirExpr::And(vec![r10_eq(vx(), HirExpr::Int(0)), r_eq_r], sp(3)),
            ),
            e2_mk_op(2, "Next", OpLevel::Action, r10_eq(vxp(), vx())),
            e2_mk_op(
                3,
                "StrictAssertInv",
                OpLevel::State,
                HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![
                        HirExpr::Bool(true),
                        HirExpr::BinOp {
                            op: BinOp::IntDiv,
                            lhs: Box::new(HirExpr::Int(1)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        },
                    ],
                    span: sp(4),
                },
            ),
            e2_mk_op(
                4,
                "ConstrAssert",
                OpLevel::Action,
                HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
                    span: sp(2),
                },
            ),
            e2_mk_op(5, "PostFalse", OpLevel::Constant, HirExpr::Bool(false)),
            e2_mk_op(
                6,
                "NextInc",
                OpLevel::Action,
                r10_eq(vxp(), HirExpr::Int(1)),
            ),
            e2_mk_op(
                7,
                "ConstrAssertPost",
                OpLevel::State,
                HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![r10_eq(vx(), HirExpr::Int(0)), HirExpr::Str(StrId(0))],
                    span: sp(2),
                },
            ),
        ],
    )
}

#[test]
fn round10_strict_assert_and_init_let_random_memoization() {
    let spec = build_round10_runtime_spec();
    let ctx_ass = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["StrictAssertInv".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_bfs(
            &HirEvaluator::new(Arc::clone(&spec)),
            &ctx_ass,
            &default_run_cfg(RunMode::Check)
        ),
        CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
    ));

    let ctx_rand = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("InitRandLet".to_owned()),
            next: Some("Next".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    for seed in 1..=10 {
        let mut cfg_s = default_run_cfg(RunMode::Check);
        cfg_s.seed = seed;
        let out = run_bfs(&HirEvaluator::new(Arc::clone(&spec)), &ctx_rand, &cfg_s);
        assert!(
            matches!(out, CheckOutcome::Success(ref s) if s.distinct_states == 1),
            "InitRandLet seed={seed} must memoize r = r cleanly, got {out:?}"
        );
    }
}

#[test]
fn round10_constraint_assert_exit14_sim_postcondition_and_cli_lncheck() {
    let spec = build_round10_runtime_spec();
    let cases = [
        ("init_CONSTRAINT", "Next", false, "ConstrAssert", 75),
        ("post_CONSTRAINT", "NextInc", false, "ConstrAssertPost", 14),
        ("ACTION_CONSTRAINT", "Next", true, "ConstrAssert", 14),
    ];
    for (label, next_name, is_action, constr_name, expect_code) in cases {
        let mut cfg_c = CfgFile {
            init: Some("Init".to_owned()),
            next: Some(next_name.to_owned()),
            ..CfgFile::default()
        };
        if is_action {
            cfg_c.action_constraints = vec![constr_name.to_owned()];
        } else {
            cfg_c.constraints = vec![constr_name.to_owned()];
        }
        let ctx_c = RuntimeContext::new(Arc::clone(&spec), cfg_c, [], 1).unwrap();
        let out_bfs = run_bfs(
            &HirEvaluator::new(Arc::clone(&spec)),
            &ctx_c,
            &default_run_cfg(RunMode::Check),
        );
        assert!(
            matches!(
                out_bfs,
                CheckOutcome::Violated(eistla_ir::Violation::AssertFailure { exit_code, .. }, _)
                    if exit_code == expect_code
            ),
            "bfs {label} Assert must exit {expect_code}, got {out_bfs:?}"
        );
        let sim_cfg = default_run_cfg(RunMode::Simulate {
            traces: 1,
            depth: 1,
        });
        let out_sim = run_simulate(&HirEvaluator::new(Arc::clone(&spec)), &ctx_c, &sim_cfg);
        assert!(
            matches!(
                out_sim,
                CheckOutcome::Violated(eistla_ir::Violation::AssertFailure { exit_code, .. }, _)
                    if exit_code == expect_code
            ),
            "simulate {label} Assert must exit {expect_code}, got {out_sim:?}"
        );
    }

    let ctx_post = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            postcondition: Some("PostFalse".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let out_post = run_simulate(
        &HirEvaluator::new(spec),
        &ctx_post,
        &default_run_cfg(RunMode::Simulate {
            traces: 1,
            depth: 1,
        }),
    );
    assert!(
        matches!(
            out_post,
            CheckOutcome::Violated(
                eistla_ir::Violation::EvalFailure {
                    exit_code: 75,
                    ref message,
                    ..
                },
                _
            ) if message.contains("POSTCONDITION")
        ),
        "simulate must enforce POSTCONDITION, got {out_post:?}"
    );

    assert!(matches!(
        parse_cli_args(&["-lncheck".to_owned(), "bogus".to_owned(), "Spec".to_owned()]),
        Err((151, _))
    ));
    assert!(
        parse_cli_args(&[
            "-lncheck".to_owned(),
            "default".to_owned(),
            "Spec".to_owned()
        ])
        .is_ok()
    );
    assert!(
        parse_cli_args(&["-lncheck".to_owned(), "final".to_owned(), "Spec".to_owned()]).is_ok()
    );
}

#[test]
fn round11_sym_active_len_1_high_atom_guard_kills_m5() {
    use eistla_ir::{AVal, AtomId, Bump, ShapeTable};
    let n = 65usize;
    let mut mapping: Vec<AtomId> = (0..n).map(|i| AtomId(u16::try_from(i).unwrap())).collect();
    mapping.swap(0, 64);
    let perm_val = Value::make_func(
        (0..n)
            .map(|i| {
                (
                    Value::Atom(AtomId(u16::try_from(i).unwrap())),
                    Value::Atom(mapping[i]),
                )
            })
            .collect(),
        sp(1),
    )
    .unwrap();
    let set_val = Value::make_set(vec![perm_val], sp(1)).unwrap();
    let sym = SymmetryGroup::from_tla_set(&set_val, n, sp(1)).unwrap();
    let shapes = ShapeTable::empty();
    let bump = Bump::with_capacity_bytes(4096);

    let pairs = [
        (
            State(Box::new([
                Value::Atom(AtomId(0)),
                Value::make_set(vec![Value::Atom(AtomId(0)), Value::Atom(AtomId(1))], sp(1))
                    .unwrap(),
            ])),
            State(Box::new([
                Value::Atom(AtomId(64)),
                Value::make_set(vec![Value::Atom(AtomId(1)), Value::Atom(AtomId(64))], sp(1))
                    .unwrap(),
            ])),
        ),
        (
            State(Box::new([
                Value::Atom(AtomId(64)),
                Value::make_set(vec![Value::Atom(AtomId(0)), Value::Atom(AtomId(1))], sp(1))
                    .unwrap(),
            ])),
            State(Box::new([
                Value::Atom(AtomId(0)),
                Value::make_set(vec![Value::Atom(AtomId(1)), Value::Atom(AtomId(64))], sp(1))
                    .unwrap(),
            ])),
        ),
    ];
    for (s_a, s_b) in &pairs {
        let a_a = [
            AVal::from_value(&s_a.0[0], &shapes, &bump).unwrap(),
            AVal::from_value(&s_a.0[1], &shapes, &bump).unwrap(),
        ];
        let a_b = [
            AVal::from_value(&s_b.0[0], &shapes, &bump).unwrap(),
            AVal::from_value(&s_b.0[1], &shapes, &bump).unwrap(),
        ];
        let fp_a = sym.canonical_fp128_aval(&a_a, &shapes).unwrap();
        let fp_b = sym.canonical_fp128_aval(&a_b, &shapes).unwrap();
        assert_eq!(
            fp_a, fp_b,
            "orbit-equivalent 65-atom states must share canonical fp128"
        );
        assert_eq!(
            sym.canonical_fp128(s_a).unwrap(),
            sym.canonical_fp128(s_b).unwrap()
        );
    }
}

fn build_round11_runtime_spec() -> Arc<CompiledSpec> {
    let mut spec = build_round10_runtime_spec();
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vxp = || HirExpr::Prime(Box::new(vx()), sp(1));
    let spec_mut = Arc::make_mut(&mut spec);
    spec_mut.ops.push(e2_mk_op(
        8,
        "InitFalse",
        OpLevel::State,
        HirExpr::Bool(false),
    ));
    spec_mut.ops.push(e2_mk_op(
        9,
        "InitTwo",
        OpLevel::State,
        HirExpr::BinOp {
            op: BinOp::In,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::SetEnum(
                vec![HirExpr::Int(0), HirExpr::Int(1)],
                sp(1),
            )),
            span: sp(1),
        },
    ));
    spec_mut.ops.push(e2_mk_op(
        10,
        "ConstrGt5",
        OpLevel::State,
        HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(vx()),
            rhs: Box::new(HirExpr::Int(5)),
            span: sp(1),
        },
    ));
    spec_mut.ops.push(e2_mk_op(
        11,
        "FcEmptyCross",
        OpLevel::State,
        HirExpr::FuncCtor {
            binders: vec![eistla_ir::Binder {
                pattern: eistla_ir::BinderPattern::Single(LocalId(40)),
                set: Box::new(HirExpr::Cross(
                    vec![
                        HirExpr::SetEnum(vec![], sp(1)),
                        HirExpr::BuiltinSet(eistla_ir::BuiltinSet::Nat),
                    ],
                    sp(1),
                )),
                span: sp(1),
            }],
            body: Box::new(HirExpr::Int(1)),
            span: sp(1),
        },
    ));
    spec_mut
        .ops
        .push(e2_mk_op(12, "Px", OpLevel::Action, vxp()));
    spec_mut.ops.push(e2_mk_op(
        13,
        "NextImpliesPx",
        OpLevel::Action,
        HirExpr::And(
            vec![
                HirExpr::Implies(
                    Box::new(r10_eq(vx(), HirExpr::Int(0))),
                    Box::new(r10_eq(
                        HirExpr::OpCall {
                            op: OpId(12),
                            args: vec![],
                            span: sp(2),
                        },
                        HirExpr::Int(1),
                    )),
                    sp(2),
                ),
                HirExpr::Implies(
                    Box::new(r10_eq(vx(), HirExpr::Int(1))),
                    Box::new(r10_eq(
                        HirExpr::OpCall {
                            op: OpId(12),
                            args: vec![],
                            span: sp(2),
                        },
                        HirExpr::Int(0),
                    )),
                    sp(2),
                ),
            ],
            sp(2),
        ),
    ));
    spec
}

#[test]
fn round11_sim_init_false_and_constr_prune() {
    let spec = build_round11_runtime_spec();
    let sim_cfg = default_run_cfg(RunMode::Simulate {
        traces: 2,
        depth: 2,
    });

    let ctx_false = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("InitFalse".to_owned()),
            next: Some("Next".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_simulate(&HirEvaluator::new(Arc::clone(&spec)), &ctx_false, &sim_cfg),
        CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 255, .. }, _)
    ));

    let ctx_pruned = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("InitTwo".to_owned()),
            next: Some("Next".to_owned()),
            constraints: vec!["ConstrGt5".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_simulate(&HirEvaluator::new(spec), &ctx_pruned, &sim_cfg),
        CheckOutcome::Success(ref s) if s.states_checked == 2
    ));
}

#[test]
fn round11_func_ctor_infinite_and_implies_alias() {
    let spec = build_round11_runtime_spec();
    let ctx_fc = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["FcEmptyCross".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_bfs(
            &HirEvaluator::new(Arc::clone(&spec)),
            &ctx_fc,
            &default_run_cfg(RunMode::Check)
        ),
        CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
    ));

    let ctx_imp = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("NextImpliesPx".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let out_imp = run_bfs(
        &HirEvaluator::new(spec),
        &ctx_imp,
        &default_run_cfg(RunMode::Check),
    );
    assert!(
        matches!(out_imp, CheckOutcome::Success(ref s) if s.distinct_states == 2),
        "Implies + Px == x' alias must yield 2 states (0, 1), got {out_imp:?}"
    );
}

#[test]
fn round12_sim_empty_constrained_inits_and_cfg_order() {
    let mut spec = build_round11_runtime_spec();
    let spec_mut = Arc::make_mut(&mut spec);
    let post_id = u16::try_from(spec_mut.ops.len()).unwrap();
    spec_mut.ops.push(e2_mk_op(
        post_id,
        "PostFalse",
        OpLevel::Constant,
        HirExpr::Bool(false),
    ));

    let ctx_post = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            init: Some("InitTwo".to_owned()),
            next: Some("Next".to_owned()),
            constraints: vec!["ConstrGt5".to_owned()],
            postcondition: Some("PostFalse".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let sim_cfg = default_run_cfg(RunMode::Simulate {
        traces: 2,
        depth: 2,
    });
    let out_post = run_simulate(&HirEvaluator::new(Arc::clone(&spec)), &ctx_post, &sim_cfg);
    assert!(
        matches!(
            out_post,
            CheckOutcome::Violated(eistla_ir::Violation::EvalFailure { exit_code: 75, .. }, _)
        ),
        "simulation with all inits filtered by CONSTRAINT must run POSTCONDITION: {out_post:?}"
    );

    let mut bad_cfg_spec = build_round11_runtime_spec();
    Arc::make_mut(&mut bad_cfg_spec)
        .assumes
        .push(eistla_ir::AssumeDef {
            name: None,
            expr: HirExpr::Bool(false),
            span: sp(1),
        });
    let ctx_bad_inv = RuntimeContext::new(
        Arc::clone(&bad_cfg_spec),
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["MissingInv".to_owned()],
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_bfs(
            &HirEvaluator::new(Arc::clone(&bad_cfg_spec)),
            &ctx_bad_inv,
            &default_run_cfg(RunMode::Check)
        ),
        CheckOutcome::ConfigError(_)
    ));
    assert!(matches!(
        run_simulate(&HirEvaluator::new(bad_cfg_spec), &ctx_bad_inv, &sim_cfg),
        CheckOutcome::ConfigError(_)
    ));
}

fn push_r13_op(
    s: &mut CompiledSpec,
    name: &str,
    params: Vec<OpParam>,
    level: OpLevel,
    body: HirExpr,
) -> OpId {
    let id = u16::try_from(s.ops.len()).unwrap();
    s.ops.push(OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params,
        is_recursive: false,
        level,
        span: sp(1),
        body: OpBody::Expr(body),
        overridable: false,
    });
    OpId(id)
}

fn build_r13_const_and_liveness_spec() -> Arc<CompiledSpec> {
    let mut spec = build_round11_runtime_spec();
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let inc_act = r10_eq(HirExpr::Prime(Box::new(vx()), sp(1)), HirExpr::Int(1));
    let box_inc = HirExpr::BoxAction {
        action: Box::new(inc_act.clone()),
        vars: Box::new(vx()),
        span: sp(1),
    };
    let not_box_neg = HirExpr::Not(
        Box::new(HirExpr::BoxAction {
            action: Box::new(HirExpr::Not(Box::new(inc_act), sp(1))),
            vars: Box::new(vx()),
            span: sp(1),
        }),
        sp(1),
    );
    let div_zero = r10_eq(
        HirExpr::BinOp {
            op: BinOp::IntDiv,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(1),
        },
        HirExpr::Int(1),
    );
    let s = Arc::make_mut(&mut spec);
    for (name, lvl, body) in [
        ("ConstFalse", OpLevel::Constant, HirExpr::Bool(false)),
        ("ConstDiv0", OpLevel::Constant, div_zero),
        (
            "BoxFalse",
            OpLevel::Temporal,
            HirExpr::Always(Box::new(HirExpr::Bool(false)), sp(1)),
        ),
        (
            "BadNotBox",
            OpLevel::Temporal,
            HirExpr::Not(Box::new(box_inc.clone()), sp(1)),
        ),
        ("BadDiamAngle", OpLevel::Temporal, not_box_neg.clone()),
        (
            "BadOrBox",
            OpLevel::Temporal,
            HirExpr::Or(vec![r10_eq(vx(), HirExpr::Int(0)), box_inc.clone()], sp(1)),
        ),
        (
            "BadBoxBox",
            OpLevel::Temporal,
            HirExpr::Always(Box::new(box_inc.clone()), sp(1)),
        ),
        (
            "BadDiamDiamAngle",
            OpLevel::Temporal,
            HirExpr::Eventually(Box::new(not_box_neg.clone()), sp(1)),
        ),
    ] {
        let _ = push_r13_op(s, name, vec![], lvl, body);
    }
    add_r13_ok_liveness_ops(s, &box_inc, &not_box_neg);
    add_r13_nested_liveness_ops(s, &box_inc, &not_box_neg);
    spec
}

fn add_r13_ok_liveness_ops(s: &mut CompiledSpec, box_inc: &HirExpr, not_box_neg: &HirExpr) {
    let _ = push_r13_op(
        s,
        "OkBoxDiamAngle",
        vec![],
        OpLevel::Temporal,
        HirExpr::Always(Box::new(not_box_neg.clone()), sp(1)),
    );
    let _ = push_r13_op(
        s,
        "OkNotBoxDiamAngle",
        vec![],
        OpLevel::Temporal,
        HirExpr::Not(
            Box::new(HirExpr::Always(Box::new(not_box_neg.clone()), sp(1))),
            sp(1),
        ),
    );
    let _ = push_r13_op(
        s,
        "OkDiamBox",
        vec![],
        OpLevel::Temporal,
        HirExpr::Eventually(Box::new(box_inc.clone()), sp(1)),
    );
    let _ = push_r13_op(
        s,
        "OkNotDiamBox",
        vec![],
        OpLevel::Temporal,
        HirExpr::Not(
            Box::new(HirExpr::Eventually(Box::new(box_inc.clone()), sp(1))),
            sp(1),
        ),
    );
    let alias_box = push_r13_op(s, "AliasBox", vec![], OpLevel::Temporal, box_inc.clone());
    let _ = push_r13_op(
        s,
        "OkDiamAlias",
        vec![],
        OpLevel::Temporal,
        HirExpr::Eventually(
            Box::new(HirExpr::OpCall {
                op: alias_box,
                args: vec![],
                span: sp(1),
            }),
            sp(1),
        ),
    );
}

fn add_r13_nested_liveness_ops(s: &mut CompiledSpec, box_inc: &HirExpr, not_box_neg: &HirExpr) {
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let ev_box = HirExpr::Eventually(Box::new(box_inc.clone()), sp(1));
    let _ = push_r13_op(
        s,
        "BadAlwEvBox",
        vec![],
        OpLevel::Temporal,
        HirExpr::Always(Box::new(ev_box), sp(1)),
    );
    let alw_ev_angle = HirExpr::Always(Box::new(not_box_neg.clone()), sp(1));
    let _ = push_r13_op(
        s,
        "BadEvAlwEvAngle",
        vec![],
        OpLevel::Temporal,
        HirExpr::Eventually(Box::new(alw_ev_angle.clone()), sp(1)),
    );
    let _ = push_r13_op(
        s,
        "BadLeadsToGf",
        vec![],
        OpLevel::Temporal,
        HirExpr::LeadsTo(
            Box::new(r10_eq(vx(), HirExpr::Int(0))),
            Box::new(alw_ev_angle),
            sp(1),
        ),
    );
    let param_box = push_r13_op(
        s,
        "ParamBox",
        vec![OpParam {
            name: "i".to_owned(),
            arity: 0,
            local: LocalId(0),
        }],
        OpLevel::Temporal,
        HirExpr::BoxAction {
            action: Box::new(r10_eq(
                HirExpr::Prime(Box::new(vx()), sp(1)),
                HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp(1),
                },
            )),
            vars: Box::new(vx()),
            span: sp(1),
        },
    );
    let _ = push_r13_op(
        s,
        "OkParamEvBox",
        vec![],
        OpLevel::Temporal,
        HirExpr::Eventually(
            Box::new(HirExpr::OpCall {
                op: param_box,
                args: vec![HirExpr::Int(0)],
                span: sp(1),
            }),
            sp(1),
        ),
    );
    let _ = push_r13_op(
        s,
        "OkAlwEvEvAngle",
        vec![],
        OpLevel::Temporal,
        HirExpr::Always(
            Box::new(HirExpr::Eventually(Box::new(not_box_neg.clone()), sp(1))),
            sp(1),
        ),
    );
}

#[test]
fn round13_constant_invariant_and_property_checks() {
    use crate::cli::format_outcome_and_exit_code;
    use crate::fast_bfs::run_fast_bfs;

    let spec = build_r13_const_and_liveness_spec();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };
    let sim_cfg = default_run_cfg(RunMode::Simulate {
        traces: 2,
        depth: 2,
    });
    let chk_cfg = default_run_cfg(RunMode::Check);

    for (invs, props, want_code, want_msg) in [
        (
            vec!["ConstFalse"],
            vec![],
            151,
            "The invariant of ConstFalse is equal to FALSE",
        ),
        (
            vec![],
            vec!["ConstFalse"],
            151,
            "The property of ConstFalse is equal to FALSE",
        ),
        (
            vec![],
            vec!["BoxFalse"],
            12,
            "Invariant BoxFalse is violated",
        ),
        (vec!["ConstDiv0"], vec![], 75, "zero"),
    ] {
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: invs.into_iter().map(str::to_owned).collect(),
            properties: props.into_iter().map(str::to_owned).collect(),
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        for (out, run_c) in [
            (run_bfs(&eval, &ctx, &chk_cfg), &chk_cfg),
            (run_fast_bfs(&eval, &bridge, &ctx, &chk_cfg), &chk_cfg),
            (run_simulate(&eval, &ctx, &sim_cfg), &sim_cfg),
        ] {
            let (code, text) = format_outcome_and_exit_code(&out, &eval, &ctx, run_c);
            assert_eq!(code, want_code, "output: {text}");
            assert!(text.contains(want_msg), "expected `{want_msg}` in `{text}`");
        }
    }
}

#[test]
fn round13_liveness_action_formula_validation() {
    use crate::cli::format_outcome_and_exit_code;

    let spec = build_r13_const_and_liveness_spec();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let chk_cfg = default_run_cfg(RunMode::Check);
    for bad in [
        "BadDiamAngle",
        "BadNotBox",
        "BadOrBox",
        "BadBoxBox",
        "BadDiamDiamAngle",
        "BadAlwEvBox",
        "BadEvAlwEvAngle",
        "BadLeadsToGf",
    ] {
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec![bad.to_owned()],
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        let out = run_bfs(&eval, &ctx, &chk_cfg);
        let (code, text) = format_outcome_and_exit_code(&out, &eval, &ctx, &chk_cfg);
        assert_eq!(code, 255, "{bad} must exit 255, got: {text}");
        assert!(
            text.contains("Temporal formulas containing actions must be of forms <>[]A or []<>A."),
            "{bad} unexpected msg: {text}"
        );
    }
    for ok in [
        "OkBoxDiamAngle",
        "OkNotBoxDiamAngle",
        "OkDiamBox",
        "OkNotDiamBox",
        "OkDiamAlias",
        "OkParamEvBox",
        "OkAlwEvEvAngle",
    ] {
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            properties: vec![ok.to_owned()],
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        let out = run_bfs(&eval, &ctx, &chk_cfg);
        let (code, _) = format_outcome_and_exit_code(&out, &eval, &ctx, &chk_cfg);
        assert!(
            code == 0 || code == 13,
            "{ok} must be accepted (0 or 13), got {code}"
        );
    }
}

fn build_r14_spec_tail(sp0: Span, vx: &HirExpr, vxp: &HirExpr) -> Vec<OpDef> {
    let box_act = |act: HirExpr| HirExpr::BoxAction {
        action: Box::new(act),
        vars: Box::new(vx.clone()),
        span: sp0,
    };
    let eq_i = |lhs: HirExpr, rhs: i64| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(HirExpr::Int(rhs)),
        span: sp0,
    };
    let stutter_eq = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(vxp.clone()),
        rhs: Box::new(vx.clone()),
        span: sp0,
    };
    vec![
        e2_mk_op(4, "ConstNonBool", OpLevel::Constant, HirExpr::Int(42)),
        e2_mk_op(
            5,
            "ConstAssert",
            OpLevel::Constant,
            HirExpr::Builtin {
                op: BuiltinOp::Assert,
                args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
                span: sp0,
            },
        ),
        e2_mk_op(6, "ConstFalse", OpLevel::Constant, HirExpr::Bool(false)),
        e2_mk_op(7, "ConstTrue", OpLevel::Constant, HirExpr::Bool(true)),
        e2_mk_op(
            8,
            "SpecConstFalse",
            OpLevel::Temporal,
            HirExpr::And(vec![HirExpr::Bool(false), box_act(stutter_eq.clone())], sp0),
        ),
        e2_mk_op(
            9,
            "SpecConstTrue",
            OpLevel::Temporal,
            HirExpr::And(vec![HirExpr::Bool(true), box_act(stutter_eq)], sp0),
        ),
        e2_mk_op(
            10,
            "SpecFalseNext",
            OpLevel::Temporal,
            HirExpr::And(
                vec![eq_i(vx.clone(), 0), box_act(HirExpr::Bool(false))],
                sp0,
            ),
        ),
        e2_mk_op(
            11,
            "SpecTrueNext",
            OpLevel::Temporal,
            HirExpr::And(vec![eq_i(vx.clone(), 0), box_act(HirExpr::Bool(true))], sp0),
        ),
    ]
}

fn build_r14_runtime_spec() -> Arc<CompiledSpec> {
    let sp0 = sp(1);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let rand_call = HirExpr::OpCall {
        op: OpId(2),
        args: Vec::new(),
        span: sp0,
    };
    let mut ops = vec![
        e2_mk_op(
            0,
            "Init",
            OpLevel::State,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vx.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp0,
            },
        ),
        e2_mk_op(
            1,
            "Next",
            OpLevel::Action,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vxp.clone()),
                rhs: Box::new(vx.clone()),
                span: sp0,
            },
        ),
        e2_mk_op(
            2,
            "RandC",
            OpLevel::Constant,
            HirExpr::Builtin {
                op: BuiltinOp::RandomElement,
                args: vec![HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(1_000_000)),
                    span: sp0,
                }],
                span: sp0,
            },
        ),
        e2_mk_op(
            3,
            "InvRand",
            OpLevel::State,
            HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(rand_call.clone()),
                        rhs: Box::new(rand_call),
                        span: sp0,
                    },
                    HirExpr::BinOp {
                        op: BinOp::Ge,
                        lhs: Box::new(vx.clone()),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp0,
                    },
                ],
                sp0,
            ),
        ),
    ];
    ops.extend(build_r14_spec_tail(sp0, &vx, &vxp));
    Arc::new(CompiledSpec {
        root_module: "R14Runtime".to_owned(),
        module_names: vec!["R14Runtime".to_owned()],
        strings: vec!["boom".to_owned()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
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
fn round14_const_random_element_and_m21_end_to_end() {
    use crate::cli::format_outcome_and_exit_code;
    use crate::fast_bfs::run_fast_bfs;

    let spec = build_r14_runtime_spec();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };
    let chk_cfg = default_run_cfg(RunMode::Check);
    let sim_cfg = default_run_cfg(RunMode::Simulate {
        traces: 3,
        depth: 4,
    });
    let rand_cfg = CfgFile {
        init: Some("Init".to_owned()),
        next: Some("Next".to_owned()),
        invariants: vec!["InvRand".to_owned()],
        ..CfgFile::default()
    };
    let rand_ctx = RuntimeContext::new(Arc::clone(&spec), rand_cfg, [], 1).unwrap();
    assert!(matches!(
        run_bfs(&eval, &rand_ctx, &chk_cfg),
        CheckOutcome::Success(st) if st.distinct_states == 1
    ));
    assert!(matches!(
        run_fast_bfs(&eval, &bridge, &rand_ctx, &chk_cfg),
        CheckOutcome::Success(st) if st.distinct_states == 1
    ));
    assert!(matches!(
        run_simulate(&eval, &rand_ctx, &sim_cfg),
        CheckOutcome::Success(_)
    ));

    for (invs, props, want_sub) in [
        (vec!["ConstNonBool"], vec![], "expected a boolean"),
        (vec![], vec!["ConstNonBool"], "expected a boolean"),
        (vec![], vec!["ConstAssert"], "boom"),
    ] {
        let cfg = CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: invs.into_iter().map(str::to_owned).collect(),
            properties: props.into_iter().map(str::to_owned).collect(),
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        for (out, run_c) in [
            (run_bfs(&eval, &ctx, &chk_cfg), &chk_cfg),
            (run_fast_bfs(&eval, &bridge, &ctx, &chk_cfg), &chk_cfg),
            (run_simulate(&eval, &ctx, &sim_cfg), &sim_cfg),
        ] {
            let (code, text) = format_outcome_and_exit_code(&out, &eval, &ctx, run_c);
            assert_eq!(code, 75, "expected 75 for {want_sub}, got {code}: {text}");
            assert!(text.contains(want_sub), "got: {text}");
        }
    }
}

#[test]
fn round14_const_init_next_spec_rejection_r2h1() {
    use crate::cli::format_outcome_and_exit_code;
    use crate::fast_bfs::run_fast_bfs;

    let spec = build_r14_runtime_spec();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    let bridge = HirFastBridge {
        hir: HirEvaluator::new(Arc::clone(&spec)),
    };
    let chk_off = RunConfig {
        check_deadlock: false,
        ..default_run_cfg(RunMode::Check)
    };
    let sim_off = RunConfig {
        check_deadlock: false,
        ..default_run_cfg(RunMode::Simulate {
            traces: 2,
            depth: 2,
        })
    };

    for (init, next, spec_name, want_sub) in [
        (Some("ConstFalse"), Some("Next"), None, "initial predicate"),
        (Some("ConstTrue"), Some("Next"), None, "initial predicate"),
        (
            Some("Init"),
            Some("ConstFalse"),
            None,
            "next-state relation",
        ),
        (Some("Init"), Some("ConstTrue"), None, "next-state relation"),
        (None, None, Some("SpecConstFalse"), "initial predicate"),
        (None, None, Some("SpecConstTrue"), "initial predicate"),
    ] {
        let cfg = CfgFile {
            init: init.map(str::to_owned),
            next: next.map(str::to_owned),
            specification: spec_name.map(str::to_owned),
            ..CfgFile::default()
        };
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        for (out, rc) in [
            (run_bfs(&eval, &ctx, &chk_off), &chk_off),
            (run_fast_bfs(&eval, &bridge, &ctx, &chk_off), &chk_off),
            (run_simulate(&eval, &ctx, &sim_off), &sim_off),
        ] {
            let (code, text) = format_outcome_and_exit_code(&out, &eval, &ctx, rc);
            assert_eq!(code, 151, "expected 151, got: {text}");
            assert!(text.contains(want_sub), "got: {text}");
        }
    }

    let false_next_ctx = RuntimeContext::new(
        Arc::clone(&spec),
        CfgFile {
            specification: Some("SpecFalseNext".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    assert!(matches!(
        run_bfs(&eval, &false_next_ctx, &chk_off),
        CheckOutcome::Success(st) if st.distinct_states == 1
    ));

    let true_next_ctx = RuntimeContext::new(
        spec,
        CfgFile {
            specification: Some("SpecTrueNext".to_owned()),
            ..CfgFile::default()
        },
        [],
        1,
    )
    .unwrap();
    let (code, _) = format_outcome_and_exit_code(
        &run_bfs(&eval, &true_next_ctx, &chk_off),
        &eval,
        &true_next_ctx,
        &chk_off,
    );
    assert_eq!(code, 75);
}

fn build_r14_sim_or_spec() -> Arc<CompiledSpec> {
    let sp0 = sp(1);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let eq0 = |lhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp0,
    };
    let step = |val| {
        HirExpr::And(
            vec![
                eq0(vx.clone()),
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vxp.clone()),
                    rhs: Box::new(HirExpr::Int(val)),
                    span: sp0,
                },
            ],
            sp0,
        )
    };
    Arc::new(CompiledSpec {
        root_module: "SimOrM13".to_owned(),
        module_names: vec!["SimOrM13".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            e2_mk_op(0, "Init", OpLevel::State, eq0(vx.clone())),
            e2_mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::Or(vec![step(1), step(2)], sp0),
            ),
            e2_mk_op(2, "Inv", OpLevel::State, eq0(vx.clone())),
            e2_mk_op(3, "Constr0", OpLevel::State, eq0(vx)),
            e2_mk_op(4, "ActConstr0", OpLevel::Action, eq0(vxp)),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    })
}

#[test]
fn round14_simulate_top_level_or_checks_siblings_before_constraints_m13() {
    let spec = build_r14_sim_or_spec();
    let eval = HirEvaluator::new(Arc::clone(&spec));
    for cfg in [
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            constraints: vec!["Constr0".to_owned()],
            ..CfgFile::default()
        },
        CfgFile {
            init: Some("Init".to_owned()),
            next: Some("Next".to_owned()),
            invariants: vec!["Inv".to_owned()],
            action_constraints: vec!["ActConstr0".to_owned()],
            ..CfgFile::default()
        },
    ] {
        let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).unwrap();
        let sim_cfg = RunConfig {
            check_deadlock: false,
            seed: 3,
            ..default_run_cfg(RunMode::Simulate {
                traces: 2,
                depth: 3,
            })
        };
        let out = run_simulate(&eval, &ctx, &sim_cfg);
        assert!(
            matches!(
                out,
                CheckOutcome::Violated(
                    eistla_ir::Violation::Invariant {
                        ref name,
                        in_init: false,
                        ..
                    },
                    _
                ) if name == "Inv"
            ),
            "expected Invariant violation before constraint filtering, got {out:?}"
        );
    }
}

#[test]
fn round15_eval_nested_prime_kills_eval_guard() {
    let sp = Span::default();
    let spec = Arc::new(CompiledSpec {
        root_module: "NestedPrime".to_owned(),
        module_names: vec!["NestedPrime".to_owned()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp,
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: Vec::new(),
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    });
    let ctx = RuntimeContext::new(Arc::clone(&spec), CfgFile::default(), [], 1).expect("rt");
    let eval = HirEvaluator::new(spec);
    let nested_prime = HirExpr::Prime(
        Box::new(HirExpr::Prime(
            Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp,
            }),
            sp,
        )),
        sp,
    );
    let err = eval
        .eval_hir(
            &ctx,
            &nested_prime,
            &[Value::Int(0)],
            Some(&[Some(Value::Int(1))]),
            false,
        )
        .unwrap_err();
    assert!(matches!(err.kind, EvalErrorKind::EvalFailure { .. }));
    assert!(err.message().contains("Nested prime"));
}
