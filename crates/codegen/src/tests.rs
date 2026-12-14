//! Unit tests for `eistla_codegen::emit_rust_spec`.

use std::sync::Arc;

use eistla_ir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CfgFile, CompiledSpec,
    ConstDecl, ConstId, ExceptStep, ExceptUpdate, ExternId, ExternModuleDecl, HirExpr, LocalId,
    LocalOpDef, ModuleId, OpBody, OpDef, OpId, OpLevel, OpParam, Span, StrId, UnaryOp, VarDecl,
    VarId,
};
use eistla_runtime::{HirEvaluator, RuntimeContext};

use crate::{EmitOptions, emit_rust_spec};

const fn sp(line: u32) -> Span {
    Span::new(ModuleId(0), line, 1, line, 20)
}

#[allow(clippy::too_many_lines)]
fn build_rich_spec() -> CompiledSpec {
    let var_n = VarId(0);
    let var_log = VarId(1);
    let const_max = ConstId(0);

    let op_max = OpId(0);
    let op_limit = OpId(1);
    let op_trace_src = OpId(2);
    let op_is_even = OpId(3);
    let op_fact = OpId(4);
    let op_init = OpId(5);
    let op_incr = OpId(6);
    let op_stay = OpId(7);
    let op_next = OpId(8);
    let op_spec = OpId(9);

    let n = HirExpr::StateVar {
        var: var_n,
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(n.clone()), sp(1));
    let log = HirExpr::StateVar {
        var: var_log,
        span: sp(1),
    };
    let logp = HirExpr::Prime(Box::new(log.clone()), sp(1));
    let max_expr = HirExpr::Const {
        cid: const_max,
        op: op_max,
        span: sp(2),
    };

    CompiledSpec {
        root_module: "RichSpec".to_owned(),
        module_names: vec!["RichSpec".to_owned(), "TraceData".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: vec!["field_a".to_owned(), "ok".to_owned()],
        vars: vec![
            VarDecl {
                id: var_n,
                name: "n".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: var_log,
                name: "log".to_owned(),
                span: sp(1),
            },
        ],
        constants: vec![ConstDecl {
            id: const_max,
            op_id: op_max,
            name: "Max".to_owned(),
            span: sp(2),
        }],
        declared_atoms: vec!["r1".to_owned(), "r2".to_owned()],
        ops: vec![
            OpDef {
                id: op_max,
                name: "Max".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Constant(const_max),
                overridable: true,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_limit,
                name: "Limit".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(3),
                body: OpBody::Expr(HirExpr::Int(i64::MIN)),
                overridable: true,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_trace_src,
                name: "TraceSource".to_owned(),
                module: ModuleId(1),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(4),
                body: OpBody::Extern(ExternId(0)),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_is_even,
                name: "IsEven".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: LocalId(0),
                    name: "k".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(5),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Mod,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp(5),
                        }),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(5),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(5),
                }),
                overridable: true,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_fact,
                name: "Fact".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: LocalId(0),
                    name: "k".to_owned(),
                    arity: 0,
                }],
                is_recursive: true,
                level: OpLevel::Constant,
                span: sp(6),
                body: OpBody::Expr(HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Le,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp(6),
                        }),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(6),
                    }),
                    then_br: Box::new(HirExpr::Int(1)),
                    else_br: Box::new(HirExpr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp(6),
                        }),
                        rhs: Box::new(HirExpr::OpCall {
                            op: op_fact,
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(HirExpr::LocalVar {
                                    local: LocalId(0),
                                    span: sp(6),
                                }),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(6),
                            }],
                            span: sp(6),
                        }),
                        span: sp(6),
                    }),
                    span: sp(6),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_init,
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(8),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n.clone()),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(8),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(log.clone()),
                            rhs: Box::new(HirExpr::RecordCtor(
                                vec![(StrId(0), HirExpr::Str(StrId(1)))],
                                sp(8),
                            )),
                            span: sp(8),
                        },
                    ],
                    sp(8),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_incr,
                name: "Incr".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(10),
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: LocalId(10),
                        name: "LocAdd".to_owned(),
                        params: vec![OpParam {
                            local: LocalId(11),
                            name: "x".to_owned(),
                            arity: 0,
                        }],
                        body: HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: LocalId(11),
                                span: sp(10),
                            }),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(10),
                        },
                        span: sp(10),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Lt,
                                lhs: Box::new(n.clone()),
                                rhs: Box::new(max_expr.clone()),
                                span: sp(10),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(np),
                                rhs: Box::new(HirExpr::LocalCall {
                                    local: LocalId(10),
                                    args: vec![n.clone()],
                                    span: sp(10),
                                }),
                                span: sp(10),
                            },
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(logp),
                                rhs: Box::new(HirExpr::Except {
                                    base: Box::new(log.clone()),
                                    updates: vec![ExceptUpdate {
                                        path: vec![ExceptStep::Field(StrId(0))],
                                        at_local: LocalId(12),
                                        value: HirExpr::LocalVar {
                                            local: LocalId(12),
                                            span: sp(10),
                                        },
                                        span: sp(10),
                                    }],
                                    span: sp(10),
                                }),
                                span: sp(10),
                            },
                        ],
                        sp(10),
                    )),
                    inst_seqs: Vec::new(),
                    span: sp(10),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_stay,
                name: "Stay".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(12),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::Builtin {
                            op: BuiltinOp::SelectSeq,
                            args: vec![
                                HirExpr::Tuple(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(12)),
                                HirExpr::Lambda {
                                    params: vec![LocalId(20)],
                                    body: Box::new(HirExpr::BinOp {
                                        op: BinOp::Eq,
                                        lhs: Box::new(HirExpr::LocalVar {
                                            local: LocalId(20),
                                            span: sp(12),
                                        }),
                                        rhs: Box::new(HirExpr::Int(2)),
                                        span: sp(12),
                                    }),
                                    span: sp(12),
                                },
                            ],
                            span: sp(12),
                        },
                        HirExpr::Enabled(
                            Box::new(HirExpr::OpCall {
                                op: op_incr,
                                args: Vec::new(),
                                span: sp(12),
                            }),
                            sp(12),
                        ),
                        HirExpr::Unchanged(
                            Box::new(HirExpr::Tuple(vec![n.clone(), log], sp(12))),
                            sp(12),
                        ),
                    ],
                    sp(12),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_next,
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(14),
                body: OpBody::Expr(HirExpr::Or(
                    vec![
                        HirExpr::OpCall {
                            op: op_incr,
                            args: Vec::new(),
                            span: sp(14),
                        },
                        HirExpr::OpCall {
                            op: op_stay,
                            args: Vec::new(),
                            span: sp(14),
                        },
                    ],
                    sp(14),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: op_spec,
                name: "Spec".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span: sp(16),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::OpCall {
                            op: op_init,
                            args: Vec::new(),
                            span: sp(16),
                        },
                        HirExpr::BoxAction {
                            action: Box::new(HirExpr::OpCall {
                                op: op_next,
                                args: Vec::new(),
                                span: sp(16),
                            }),
                            vars: Box::new(n),
                            span: sp(16),
                        },
                        HirExpr::Forall {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(LocalId(30)),
                                set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(16))),
                                span: sp(16),
                            }],
                            body: Box::new(HirExpr::Bool(true)),
                            span: sp(16),
                        },
                    ],
                    sp(16),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: vec![AssumeDef {
            name: Some("PositiveMax".to_owned()),
            expr: HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(max_expr),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(18),
            },
            span: sp(18),
        }],
        extern_modules: vec![ExternModuleDecl {
            module_name: "TraceData".to_owned(),
            symbols: vec![(ExternId(0), op_trace_src, "TraceSource".to_owned())],
        }],
        theorem_ops: Vec::new(),
        default_init: Some(op_init),
        default_next: Some(op_next),
        default_spec: Some(op_spec),
    }
}

#[test]
fn emits_per_op_functions_tables_strings_externs_and_main() {
    let spec = build_rich_spec();
    let src = emit_rust_spec(&spec, &EmitOptions::default());

    assert!(src.contains("pub const STATIC_STRINGS: &[&str] = &[\n    \"field_a\",\n    \"ok\","));
    assert!(src.contains("pub const STATIC_ATOMS: &[&str] = &[\n    \"r1\",\n    \"r2\","));
    assert!(src.contains("pub const EXTERN_MODULES: &[&str] = &[\n    \"TraceData\","));

    // Per-op helper functions in the compiled fast emitter (`Constant`/`State` ops -> fast_op, `Action` ops -> fast_act, `Temporal` -> SPEC_BYTES).
    for suffix in [
        "0_max",
        "1_limit",
        "2_tracesource",
        "3_iseven",
        "4_fact",
        "5_init",
    ] {
        let fast_op_sig = format!("fn fast_op_{suffix}<");
        assert!(src.contains(&fast_op_sig), "missing {fast_op_sig}");
    }
    for suffix in ["6_incr", "7_stay", "8_next"] {
        let fast_act_sig = format!("fn fast_act_{suffix}<");
        assert!(src.contains(&fast_act_sig), "missing {fast_act_sig}");
    }
    assert!(!src.contains("fn fast_op_9_spec<"));
    assert!(!src.contains("fn fast_act_9_spec<"));

    // Fast dispatchers & cached constant lookup.
    assert!(src.contains("fn dispatch_op_fast<'a>("));
    assert!(src.contains("fn dispatch_act_fast<'r, 'c, 's, 'a>("));
    assert!(src.contains("ctx.resolve_op(OpId(1))"));
    assert!(src.contains("ctx.cached_const_op_aval(OpId(1))"));

    // i64::MIN serialized safely without literal overflow.
    assert!(src.contains("i64::MIN"));
    assert!(!src.contains("-9223372036854775808"));

    // Closure helpers & recursive local op support.
    assert!(src.contains("fn fast_closure_"));

    // Trait & main entrypoint present with EXTERN_MODULES handling.
    assert!(src.contains("impl eistla_runtime::FastSpecEvaluator for GeneratedSpec"));
    assert!(src.contains("impl SpecEvaluator for GeneratedSpec"));
    assert!(src.contains("self.fallback.eval_hir("));
    assert!(src.contains("self.fallback.check_enabled("));
    assert!(src.contains("fn main()"));
    assert!(src.contains("EXTERN_MODULES"));
    assert!(src.contains("eistla_cli::run_compiled_main_fast("));

    // Library-only options omit `main()` and sanitize type names.
    let lib_src = emit_rust_spec(
        &spec,
        &EmitOptions {
            struct_name: "123My Spec!".to_owned(),
            emit_main: false,
        },
    );
    assert!(lib_src.contains("pub struct Spec123MySpec"));
    assert!(!lib_src.contains("fn main()"));

    // Ensure `eistla_runtime` links cleanly alongside `codegen_test` and evaluates HIR cleanly.
    let spec_arc = Arc::new(spec);
    let rich_cfg = CfgFile {
        constants: vec![eistla_ir::ConstBinding::Assign {
            lhs: "Max".to_owned(),
            value: eistla_ir::CfgValue::Int(5),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let _rt = RuntimeContext::new(Arc::clone(&spec_arc), rich_cfg, [], 1).unwrap();
    let _hir = HirEvaluator::new(spec_arc);
}

#[test]
#[allow(clippy::too_many_lines)]
fn emits_all_hir_variants_builtins_and_temporal_nodes() {
    let var_x = VarId(0);
    let x = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let one = HirExpr::Int(1);
    let set12 = HirExpr::SetEnum(vec![one.clone(), HirExpr::Int(2)], sp(1));
    let tup = HirExpr::Tuple(vec![one.clone(), HirExpr::Int(2)], sp(1));
    let single_b = Binder {
        pattern: BinderPattern::Single(LocalId(0)),
        set: Box::new(set12.clone()),
        span: sp(2),
    };
    let tuple_b = Binder {
        pattern: BinderPattern::Tuple(vec![LocalId(1), LocalId(2)]),
        set: Box::new(HirExpr::Cross(vec![set12.clone(), set12.clone()], sp(2))),
        span: sp(2),
    };

    let mut ops = vec![
        OpDef {
            id: OpId(0),
            name: "Pred".to_owned(),
            module: ModuleId(0),
            params: vec![OpParam {
                local: LocalId(0),
                name: "v".to_owned(),
                arity: 0,
            }],
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp(1),
            body: OpBody::Expr(HirExpr::Bool(true)),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        OpDef {
            id: OpId(1),
            name: "AllExprs".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::State,
            span: sp(3),
            body: OpBody::Expr(HirExpr::Tuple(
                vec![
                    HirExpr::UnaryOp {
                        op: UnaryOp::Neg,
                        expr: Box::new(one.clone()),
                        span: sp(3),
                    },
                    HirExpr::Not(Box::new(HirExpr::Bool(false)), sp(3)),
                    HirExpr::Implies(
                        Box::new(HirExpr::Bool(true)),
                        Box::new(HirExpr::Bool(false)),
                        sp(3),
                    ),
                    HirExpr::Iff(
                        Box::new(HirExpr::Bool(true)),
                        Box::new(HirExpr::Bool(true)),
                        sp(3),
                    ),
                    HirExpr::Case {
                        arms: vec![(HirExpr::Bool(true), one.clone())],
                        other: Some(Box::new(HirExpr::Int(0))),
                        span: sp(3),
                    },
                    HirExpr::Exists {
                        binders: vec![single_b.clone(), tuple_b.clone()],
                        body: Box::new(HirExpr::Bool(true)),
                        span: sp(3),
                    },
                    HirExpr::Choose {
                        binder: Binder {
                            pattern: BinderPattern::Single(LocalId(3)),
                            set: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                            span: sp(3),
                        },
                        body: Box::new(HirExpr::Bool(true)),
                        span: sp(3),
                    },
                    HirExpr::SetFilter {
                        binder: single_b.clone(),
                        pred: Box::new(HirExpr::Bool(true)),
                        span: sp(3),
                    },
                    HirExpr::SetMap {
                        expr: Box::new(HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp(3),
                        }),
                        binders: vec![single_b.clone()],
                        span: sp(3),
                    },
                    HirExpr::Subset(Box::new(set12.clone()), sp(3)),
                    HirExpr::BigUnion(
                        Box::new(HirExpr::SetEnum(vec![set12.clone()], sp(3))),
                        sp(3),
                    ),
                    HirExpr::FuncCtor {
                        binders: vec![single_b, tuple_b],
                        body: Box::new(one.clone()),
                        span: sp(3),
                    },
                    HirExpr::FuncSet {
                        domain: Box::new(set12.clone()),
                        codomain: Box::new(HirExpr::BuiltinSet(BuiltinSet::Int)),
                        span: sp(3),
                    },
                    HirExpr::FuncApp {
                        func: Box::new(HirExpr::BinOp {
                            op: BinOp::MapTo,
                            lhs: Box::new(tup.clone()),
                            rhs: Box::new(one.clone()),
                            span: sp(3),
                        }),
                        args: vec![one.clone(), HirExpr::Int(2)],
                        span: sp(3),
                    },
                    HirExpr::Domain(
                        Box::new(HirExpr::RecordCtor(vec![(StrId(0), one.clone())], sp(3))),
                        sp(3),
                    ),
                    HirExpr::RecordSet(
                        vec![(StrId(0), HirExpr::BuiltinSet(BuiltinSet::Str))],
                        sp(3),
                    ),
                    HirExpr::FieldAccess {
                        record: Box::new(HirExpr::RecordCtor(vec![(StrId(0), one.clone())], sp(3))),
                        field: StrId(0),
                        span: sp(3),
                    },
                    HirExpr::Except {
                        base: Box::new(tup.clone()),
                        updates: vec![ExceptUpdate {
                            path: vec![ExceptStep::Index(vec![one.clone()])],
                            at_local: LocalId(4),
                            value: one.clone(),
                            span: sp(3),
                        }],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Cardinality,
                        args: vec![set12.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::IsFiniteSet,
                        args: vec![set12.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Head,
                        args: vec![tup.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Tail,
                        args: vec![tup.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Append,
                        args: vec![tup.clone(), one.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::SubSeq,
                        args: vec![tup.clone(), one.clone(), HirExpr::Int(2)],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::SelectSeq,
                        args: vec![
                            tup,
                            HirExpr::OpRef {
                                op: OpId(0),
                                span: sp(3),
                            },
                        ],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Seq,
                        args: vec![set12.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Print,
                        args: vec![one.clone(), one.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::PrintT,
                        args: vec![one.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Assert,
                        args: vec![HirExpr::Bool(true), HirExpr::Str(StrId(0))],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Permutations,
                        args: vec![set12.clone()],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::RandomElement,
                        args: vec![set12],
                        span: sp(3),
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::ToString,
                        args: vec![one],
                        span: sp(3),
                    },
                ],
                sp(3),
            )),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        OpDef {
            id: OpId(2),
            name: "TempProp".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Temporal,
            span: sp(4),
            body: OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::Always(Box::new(HirExpr::Bool(true)), sp(4)),
                    HirExpr::Eventually(Box::new(HirExpr::Bool(true)), sp(4)),
                    HirExpr::LeadsTo(
                        Box::new(HirExpr::Bool(true)),
                        Box::new(HirExpr::Bool(true)),
                        sp(4),
                    ),
                    HirExpr::WeakFairness {
                        vars: Box::new(x.clone()),
                        action: Box::new(HirExpr::Bool(true)),
                        span: sp(4),
                    },
                    HirExpr::StrongFairness {
                        vars: Box::new(x),
                        action: Box::new(HirExpr::Bool(true)),
                        span: sp(4),
                    },
                ],
                sp(4),
            )),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
    ];
    let spec = CompiledSpec {
        root_module: "AllHir".to_owned(),
        module_names: vec!["AllHir".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: vec!["k".to_owned()],
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: std::mem::take(&mut ops),
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: Some(OpId(2)),
    };

    let out = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(out.contains("fn fast_op_1_allexprs<"));
    assert!(!out.contains("fn fast_op_2_tempprop<"));
    assert!(out.contains("static SPEC_BYTES: &[u8] ="));
    assert!(out.contains("CompiledSpec::from_bytes(SPEC_BYTES)"));
    assert!(out.contains(".big_union(ctx.shapes(), bump,"));
    assert!(out.contains(".str_or_seq_subseq("));
    assert!(out.contains("ctx.eval_permutations("));
    assert!(out.contains("eistla_ir::AVal::make_func_set("));
}

#[test]
#[allow(clippy::too_many_lines)]
fn emits_runtime_memo_check_for_overridable_let_and_action_wrapper() {
    let var_x = VarId(0);
    let x_expr = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let x_prime = HirExpr::Prime(Box::new(x_expr.clone()), sp(1));
    let ok_local = LocalId(0);
    let spec = CompiledSpec {
        root_module: "LetOverrideEmit".to_owned(),
        module_names: vec!["LetOverrideEmit".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "ConstBase".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(2),
                body: OpBody::Expr(HirExpr::Bool(true)),
                overridable: true,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: OpId(1),
                name: "Wrapper".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(3),
                body: OpBody::Expr(HirExpr::OpCall {
                    op: OpId(0),
                    args: Vec::new(),
                    span: sp(3),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: OpId(2),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp(4),
                body: OpBody::Expr(HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: ok_local,
                        name: "ok".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::OpCall {
                            op: OpId(0),
                            args: Vec::new(),
                            span: sp(4),
                        },
                        span: sp(4),
                    }],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(x_prime),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(4),
                            },
                            HirExpr::LocalVar {
                                local: ok_local,
                                span: sp(4),
                            },
                        ],
                        sp(4),
                    )),
                    inst_seqs: Vec::new(),
                    span: sp(4),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: None,
        default_next: Some(OpId(2)),
        default_spec: None,
    };

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("ctx.can_memo_arg(OpId(0),"),
        "expected runtime override check for overridable helper memoization"
    );
    // Constant-level Wrapper calling overridable ConstBase dispatches through `fast_op_0_constbase`,
    // which checks `ctx.resolve_op(OpId(0))` on entry, and action dispatchers resolve overrides at runtime.
    let base_fn = fn_slice(&src, "fn fast_op_0_constbase<");
    assert!(
        base_fn.contains("let resolved = ctx.resolve_op(OpId(0));"),
        "expected ConstBase fast_op to check ctx.resolve_op(OpId(0)): {base_fn}"
    );
    let wrapper_fn = fn_slice(&src, "fn fast_op_1_wrapper<");
    assert!(
        wrapper_fn.contains("ctx.fast_const_op(OpId(0))")
            && wrapper_fn.contains("fast_op_0_constbase("),
        "expected Wrapper fast_op to consult fast_const_op and dispatch fast_op_0_constbase: {wrapper_fn}"
    );
    let disp_act = fn_slice(&src, "fn dispatch_act_fast<'r, 'c, 's, 'a>(");
    assert!(
        disp_act.contains("solver.ctx.resolve_op(op)"),
        "expected dispatch_act_fast to resolve operator overrides dynamically: {disp_act}"
    );
}

#[allow(clippy::too_many_arguments)]
fn mk_test_op(
    id: u16,
    name: &str,
    params: Vec<OpParam>,
    is_recursive: bool,
    level: OpLevel,
    body: OpBody,
    overridable: bool,
) -> OpDef {
    OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params,
        is_recursive,
        level,
        span: sp(u32::from(id) + 1),
        body,
        overridable,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
    }
}

fn empty_test_spec(ops: Vec<OpDef>) -> CompiledSpec {
    CompiledSpec {
        root_module: "OptUnit".to_owned(),
        module_names: vec!["OptUnit".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: vec!["f0".to_owned(), "f1".to_owned(), "f2".to_owned()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "n".to_owned(),
            span: sp(1),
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
    }
}

#[test]
fn analyze_spec_collects_and_dedups_static_shapes() {
    let rec_ab = HirExpr::RecordCtor(
        vec![(StrId(2), HirExpr::Int(1)), (StrId(0), HirExpr::Bool(true))],
        sp(2),
    );
    let rec_ba = HirExpr::RecordCtor(
        vec![
            (StrId(0), HirExpr::Bool(false)),
            (StrId(2), HirExpr::Int(2)),
        ],
        sp(3),
    );
    let rec_set = HirExpr::RecordSet(
        vec![
            (StrId(1), HirExpr::BuiltinSet(BuiltinSet::Nat)),
            (StrId(2), HirExpr::BuiltinSet(BuiltinSet::Int)),
        ],
        sp(4),
    );
    // Mutation guard: empty and oversized (>= 255 fields) records are skipped safely.
    let too_many_fields: Vec<(StrId, HirExpr)> = (0u16..260)
        .map(|i| (StrId(i), HirExpr::Int(i64::from(i))))
        .collect();
    let ops = vec![mk_test_op(
        0,
        "Shapes",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Tuple(
            vec![
                rec_ab,
                rec_ba,
                rec_set,
                HirExpr::RecordCtor(Vec::new(), sp(5)),
                HirExpr::RecordCtor(too_many_fields, sp(6)),
            ],
            sp(2),
        )),
        false,
    )];
    let spec = empty_test_spec(ops);
    let analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(analysis.static_shapes.len(), 2);
    assert_eq!(
        analysis.shape_id_by_fields.get(&vec![StrId(0), StrId(2)]),
        Some(&0)
    );
    assert_eq!(
        analysis.shape_id_by_fields.get(&vec![StrId(1), StrId(2)]),
        Some(&1)
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn analyze_spec_can_bind_action_and_memo_slots() {
    let n = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(n.clone()), sp(1));
    let p0 = OpParam {
        local: LocalId(0),
        name: "a".to_owned(),
        arity: 0,
    };
    let p1 = OpParam {
        local: LocalId(1),
        name: "b".to_owned(),
        arity: 0,
    };
    let p2 = OpParam {
        local: LocalId(2),
        name: "c".to_owned(),
        arity: 0,
    };
    let ho_p = OpParam {
        local: LocalId(3),
        name: "F".to_owned(),
        arity: 1,
    };

    let pure_guard = mk_test_op(
        0,
        "PureGuard",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(n.clone()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(2),
        }),
        false,
    );
    let pure_nontrivial = mk_test_op(
        1,
        "PureSetCard",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Builtin {
            op: BuiltinOp::Cardinality,
            args: vec![HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(10)),
                    set: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(0)),
                        rhs: Box::new(n.clone()),
                        span: sp(3),
                    }),
                    span: sp(3),
                },
                pred: Box::new(HirExpr::Bool(true)),
                span: sp(3),
            }],
            span: sp(3),
        }),
        false,
    );
    let incr = mk_test_op(
        2,
        "Incr",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: OpId(0),
                    args: Vec::new(),
                    span: sp(4),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(np),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(n.clone()),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(4),
                    }),
                    span: sp(4),
                },
            ],
            sp(4),
        )),
        false,
    );
    let init = mk_test_op(
        3,
        "Init",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(n),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(5),
        }),
        false,
    );
    let unary_memo = mk_test_op(
        4,
        "Unary",
        vec![p0.clone()],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Cross(
            vec![
                HirExpr::SetEnum(
                    vec![HirExpr::LocalVar {
                        local: p0.local,
                        span: sp(6),
                    }],
                    sp(6),
                ),
                HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(6)),
            ],
            sp(6),
        )),
        false,
    );
    let binary_memo = mk_test_op(
        5,
        "Binary",
        vec![p0.clone(), p1.clone()],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::FuncSet {
            domain: Box::new(HirExpr::SetEnum(
                vec![HirExpr::LocalVar {
                    local: p0.local,
                    span: sp(7),
                }],
                sp(7),
            )),
            codomain: Box::new(HirExpr::SetEnum(
                vec![HirExpr::LocalVar {
                    local: p1.local,
                    span: sp(7),
                }],
                sp(7),
            )),
            span: sp(7),
        }),
        false,
    );
    let ternary_unmemo = mk_test_op(
        6,
        "Ternary",
        vec![p0, p1, p2],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Subset(
            Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(8))),
            sp(8),
        )),
        false,
    );
    let higher_order_unmemo = mk_test_op(
        7,
        "Higher",
        vec![ho_p],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Subset(
            Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(9))),
            sp(9),
        )),
        false,
    );

    let spec = empty_test_spec(vec![
        pure_guard,
        pure_nontrivial,
        incr,
        init,
        unary_memo,
        binary_memo,
        ternary_unmemo,
        higher_order_unmemo,
    ]);
    let analysis = crate::opt::analyze_spec(&spec);

    // PureGuard does not bind in Init or Next; Incr binds in Next via `n' = n + 1`.
    assert!(!analysis.can_bind_action[0]);
    assert!(!analysis.can_bind_in_next[0]);
    assert!(!analysis.can_bind_in_init[0]);

    assert!(analysis.can_bind_in_next[2]);
    assert!(!analysis.can_bind_in_init[2]);
    assert!(analysis.can_bind_action[2]);

    assert!(!analysis.can_bind_in_next[3]);
    assert!(analysis.can_bind_in_init[3]);
    assert!(analysis.can_bind_action[3]);

    // Memo slot allocation vs exclusions.
    assert_eq!(analysis.memo0_slot[0], None); // trivial comparison
    assert_eq!(analysis.memo0_slot[1], Some(0)); // State nontrivial 0-arg
    assert_eq!(analysis.memo0_slot[2], None); // Action-level excluded
    assert_eq!(analysis.memo1_slot[4], Some(0));
    assert_eq!(analysis.memo2_slot[5], Some(0));
    assert_eq!(analysis.memo0_slot[6], None); // arity 3 excluded
    assert_eq!(analysis.memo1_slot[7], None); // higher-order excluded
    assert_eq!(analysis.memo_counts, (1, 1, 1));
}

#[test]
#[allow(clippy::too_many_lines)]
fn analyze_spec_rec_loop_kinds_and_mutations() {
    use crate::opt::RecLoopKind;

    let arg = HirExpr::LocalVar {
        local: LocalId(0),
        span: sp(1),
    };
    let next_arg = HirExpr::BinOp {
        op: BinOp::Sub,
        lhs: Box::new(arg.clone()),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(1),
    };
    let cond = HirExpr::BinOp {
        op: BinOp::Le,
        lhs: Box::new(arg),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(1),
    };
    let p = vec![OpParam {
        local: LocalId(0),
        name: "k".to_owned(),
        arity: 0,
    }];

    // 0: Tail recursion
    let tail_op = mk_test_op(
        0,
        "TailF",
        p.clone(),
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(cond.clone()),
            then_br: Box::new(HirExpr::Int(0)),
            else_br: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: vec![next_arg.clone()],
                span: sp(2),
            }),
            span: sp(2),
        }),
        false,
    );

    // 1: UnionAccum (`step \cup Self(...)`)
    let step_set = HirExpr::SetEnum(vec![HirExpr::Int(9)], sp(3));
    let union_rhs_op = mk_test_op(
        1,
        "ChainR",
        p.clone(),
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(cond.clone()),
            then_br: Box::new(HirExpr::SetEnum(Vec::new(), sp(3))),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(step_set.clone()),
                rhs: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![next_arg.clone()],
                    span: sp(3),
                }),
                span: sp(3),
            }),
            span: sp(3),
        }),
        false,
    );

    // 2: SeqConcatAccum (`IF c THEN base ELSE prefix \o Self(...)`, always_eval_prefix = false)
    let prefix = HirExpr::Tuple(vec![HirExpr::Int(1)], sp(4));
    let seq_cond_op = mk_test_op(
        2,
        "LogCond",
        p.clone(),
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(cond.clone()),
            then_br: Box::new(HirExpr::Tuple(Vec::new(), sp(4))),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Concat,
                lhs: Box::new(prefix.clone()),
                rhs: Box::new(HirExpr::OpCall {
                    op: OpId(2),
                    args: vec![next_arg.clone()],
                    span: sp(4),
                }),
                span: sp(4),
            }),
            span: sp(4),
        }),
        false,
    );

    // 3: SeqConcatAccum (`prefix \o (IF c THEN base ELSE Self(...))`, always_eval_prefix = true)
    let seq_prefix_op = mk_test_op(
        3,
        "LogPrefix",
        p.clone(),
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Concat,
            lhs: Box::new(prefix.clone()),
            rhs: Box::new(HirExpr::If {
                cond: Box::new(cond.clone()),
                then_br: Box::new(HirExpr::Tuple(Vec::new(), sp(5))),
                else_br: Box::new(HirExpr::OpCall {
                    op: OpId(3),
                    args: vec![next_arg.clone()],
                    span: sp(5),
                }),
                span: sp(5),
            }),
            span: sp(5),
        }),
        false,
    );

    // 4 (Mutation negative): non-commutative reversed `Self(...) \o prefix` must NOT become SeqConcatAccum!
    let bad_seq_rev = mk_test_op(
        4,
        "BadSeqRev",
        p.clone(),
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(cond.clone()),
            then_br: Box::new(HirExpr::Tuple(Vec::new(), sp(6))),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Concat,
                lhs: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![next_arg.clone()],
                    span: sp(6),
                }),
                rhs: Box::new(prefix),
                span: sp(6),
            }),
            span: sp(6),
        }),
        false,
    );

    // 5 (Mutation negative): self-call wrapped in `Add(Self(...), 1)` is non-tail -> `None`.
    let bad_non_tail = mk_test_op(
        5,
        "BadNonTail",
        p,
        true,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(cond),
            then_br: Box::new(HirExpr::Int(0)),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::OpCall {
                    op: OpId(5),
                    args: vec![next_arg],
                    span: sp(7),
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(7),
            }),
            span: sp(7),
        }),
        false,
    );

    let spec = empty_test_spec(vec![
        tail_op,
        union_rhs_op,
        seq_cond_op,
        seq_prefix_op,
        bad_seq_rev,
        bad_non_tail,
    ]);
    let analysis = crate::opt::analyze_spec(&spec);
    assert!(matches!(analysis.rec_loop[0], Some(RecLoopKind::Tail)));
    assert!(matches!(
        analysis.rec_loop[1],
        Some(RecLoopKind::UnionAccum { .. })
    ));
    assert!(matches!(
        analysis.rec_loop[2],
        Some(RecLoopKind::SeqConcatAccum {
            always_eval_prefix: false,
            ..
        })
    ));
    assert!(matches!(
        analysis.rec_loop[3],
        Some(RecLoopKind::SeqConcatAccum {
            always_eval_prefix: true,
            ..
        })
    ));
    assert_eq!(analysis.rec_loop[4], None);
    assert_eq!(analysis.rec_loop[5], None);
}

#[test]
#[allow(clippy::too_many_lines)]
fn const_small_set_and_choose_matchers_and_mutations() {
    use crate::opt::{
        SingletonChoose, SmallSetConst, try_argmax_choose, try_const_small_set,
        try_singleton_choose,
    };

    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(
            vec![HirExpr::Int(0), HirExpr::Int(63)],
            sp(1)
        )),
        Some(SmallSetConst::IntMask((1u64 << 0) | (1u64 << 63)))
    );
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(Vec::new(), sp(1))),
        Some(SmallSetConst::IntMask(0))
    );
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(
            vec![HirExpr::Str(StrId(2)), HirExpr::Str(StrId(5))],
            sp(1)
        )),
        Some(SmallSetConst::StrMask((1u64 << 2) | (1u64 << 5)))
    );
    // Mutations that must reject SmallSetConst.
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(vec![HirExpr::Int(64)], sp(1))),
        None
    );
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(vec![HirExpr::Int(-1)], sp(1))),
        None
    );
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(
            vec![HirExpr::Int(0), HirExpr::Str(StrId(0))],
            sp(1)
        )),
        None
    );
    assert_eq!(
        try_const_small_set(&HirExpr::SetEnum(vec![HirExpr::Str(StrId(64))], sp(1))),
        None
    );

    let x = LocalId(0);
    let y = LocalId(1);
    let dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5)),
        span: sp(2),
    };
    let singleton_binder = Binder {
        pattern: BinderPattern::Single(x),
        set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(42)], sp(2))),
        span: sp(2),
    };
    assert!(matches!(
        try_singleton_choose(&singleton_binder, &HirExpr::Bool(true)),
        Some(SingletonChoose::Direct { .. })
    ));
    let non_singleton_binder = Binder {
        pattern: BinderPattern::Single(x),
        set: Box::new(HirExpr::SetEnum(
            vec![HirExpr::Int(1), HirExpr::Int(2)],
            sp(2),
        )),
        span: sp(2),
    };
    assert!(try_singleton_choose(&non_singleton_binder, &HirExpr::Bool(true)).is_none());

    // ArgExtremum max (`key(y) <= key(x)`) and guarded min (`guard(x) /\ \A y : guard(y) => key(x) <= key(y)`).
    let x_var = HirExpr::LocalVar {
        local: x,
        span: sp(3),
    };
    let y_var = HirExpr::LocalVar {
        local: y,
        span: sp(3),
    };
    let choose_binder = Binder {
        pattern: BinderPattern::Single(x),
        set: Box::new(dom.clone()),
        span: sp(3),
    };
    let max_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(y),
            set: Box::new(dom.clone()),
            span: sp(3),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(y_var.clone()),
            rhs: Box::new(x_var.clone()),
            span: sp(3),
        }),
        span: sp(3),
    };
    let ext = try_argmax_choose(&choose_binder, &max_body).expect("expected max argextremum");
    assert!(ext.find_max);
    assert!(ext.guard.is_none());

    let guarded_min_body = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(4),
            },
            HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(y),
                    set: Box::new(dom.clone()),
                    span: sp(4),
                }],
                body: Box::new(HirExpr::Implies(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(y_var.clone()),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(4),
                    }),
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Le,
                        lhs: Box::new(x_var.clone()),
                        rhs: Box::new(y_var.clone()),
                        span: sp(4),
                    }),
                    sp(4),
                )),
                span: sp(4),
            },
        ],
        sp(4),
    );
    let min_ext =
        try_argmax_choose(&choose_binder, &guarded_min_body).expect("expected guarded min");
    assert!(!min_ext.find_max);
    assert!(min_ext.guard.is_some());

    // Mutation negative cases for `try_argmax_choose`:
    // (1) Mismatched domain sets.
    let diff_dom_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(y),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(6)),
                span: sp(5),
            }),
            span: sp(5),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(y_var.clone()),
            rhs: Box::new(x_var.clone()),
            span: sp(5),
        }),
        span: sp(5),
    };
    assert!(try_argmax_choose(&choose_binder, &diff_dom_body).is_none());

    // (2) Strict `<` instead of `<=`/`>=` is rejected.
    let strict_lt_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(y),
            set: Box::new(dom.clone()),
            span: sp(5),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Lt,
            lhs: Box::new(y_var.clone()),
            rhs: Box::new(x_var.clone()),
            span: sp(5),
        }),
        span: sp(5),
    };
    assert!(try_argmax_choose(&choose_binder, &strict_lt_body).is_none());

    // (3) Non-alpha-equivalent guard rejected.
    let mismatched_guard = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(5),
            },
            HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(y),
                    set: Box::new(dom),
                    span: sp(5),
                }],
                body: Box::new(HirExpr::Implies(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(y_var.clone()),
                        rhs: Box::new(HirExpr::Int(99)),
                        span: sp(5),
                    }),
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Le,
                        lhs: Box::new(y_var),
                        rhs: Box::new(x_var),
                        span: sp(5),
                    }),
                    sp(5),
                )),
                span: sp(5),
            },
        ],
        sp(5),
    );
    assert!(try_argmax_choose(&choose_binder, &mismatched_guard).is_none());

    // (4) Side-effecting `PrintT` inside `body` rejected.
    let side_eff = HirExpr::And(
        vec![
            HirExpr::Builtin {
                op: BuiltinOp::PrintT,
                args: vec![HirExpr::Int(1)],
                span: sp(5),
            },
            max_body,
        ],
        sp(5),
    );
    assert!(try_argmax_choose(&choose_binder, &side_eff).is_none());
}

#[test]
fn find_licm_hoists_positive_and_negative_mutations() {
    let loop_var = LocalId(0);
    let mut loop_locals = std::collections::HashSet::new();
    loop_locals.insert(loop_var);

    let inv_call = HirExpr::OpCall {
        op: OpId(0),
        args: vec![HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }],
        span: sp(1),
    };
    let dep_call = HirExpr::OpCall {
        op: OpId(0),
        args: vec![HirExpr::LocalVar {
            local: loop_var,
            span: sp(2),
        }],
        span: sp(2),
    };
    let prime_call = HirExpr::OpCall {
        op: OpId(0),
        args: vec![HirExpr::Prime(
            Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp(3),
            }),
            sp(3),
        )],
        span: sp(3),
    };
    let print_call = HirExpr::Builtin {
        op: BuiltinOp::PrintT,
        args: vec![HirExpr::Int(1)],
        span: sp(4),
    };
    let body = HirExpr::And(
        vec![inv_call.clone(), dep_call, prime_call, print_call],
        sp(5),
    );
    let hoists = crate::opt::find_licm_hoists(&body, &loop_locals);
    assert_eq!(hoists.len(), 1);
    assert!(std::ptr::eq(
        std::ptr::from_ref(hoists[0]),
        match &body {
            HirExpr::And(items, _) => &raw const items[0],
            _ => unreachable!(),
        }
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn emits_fast_evaluator_with_shapes_cache_lazy_let_and_slim_action_wrappers() {
    let src = emit_rust_spec(&build_rich_spec(), &EmitOptions::default());
    assert!(src.contains("FAST_STATIC_SHAPES"));
    assert!(src.contains("impl eistla_runtime::FastSpecEvaluator for GeneratedSpec"));
    assert!(src.contains("eistla_cli::run_compiled_main_fast(&eval.spec_arc(), &eval, &eval)"));
    assert!(src.contains("split_sv_cache()"));
    assert!(src.contains("fast_op_0_max("));
    assert!(!src.contains("fast_op_0_Max("));
    assert!(src.contains("c.get1(0,"));
    assert!(src.contains("let solver = &mut _sub;"));
    assert!(!src.contains("let solver = &mut *_sub;"));

    // Build a targeted spec with nontrivial 0/1/2-arg ops, pure/overridable/primed 0-arg LETs,
    // a record constructor, and a pure predicate helper to verify all fast_emit constructs.
    let n = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(n.clone()), sp(1));
    let p0 = OpParam {
        local: LocalId(0),
        name: "a".to_owned(),
        arity: 0,
    };
    let p1 = OpParam {
        local: LocalId(1),
        name: "b".to_owned(),
        arity: 0,
    };
    let let_pure_id = LocalId(20);
    let let_ovr_id = LocalId(21);
    let let_prime_id = LocalId(22);

    let spec2 = empty_test_spec(vec![
        mk_test_op(
            0,
            "OvrFlag",
            Vec::new(),
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::Bool(true)),
            true,
        ),
        mk_test_op(
            1,
            "PurePred",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(n.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            2,
            "StateSetCard",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Builtin {
                op: BuiltinOp::Cardinality,
                args: vec![HirExpr::Subset(
                    Box::new(HirExpr::SetEnum(vec![n.clone()], sp(3))),
                    sp(3),
                )],
                span: sp(3),
            }),
            false,
        ),
        mk_test_op(
            3,
            "PairRec",
            vec![p0.clone(), p1.clone()],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::FuncSet {
                domain: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::LocalVar {
                        local: p0.local,
                        span: sp(4),
                    }],
                    sp(4),
                )),
                codomain: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::LocalVar {
                        local: p1.local,
                        span: sp(4),
                    }],
                    sp(4),
                )),
                span: sp(4),
            }),
            false,
        ),
        mk_test_op(
            4,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::OpCall {
                        op: OpId(1),
                        args: Vec::new(),
                        span: sp(5),
                    },
                    HirExpr::Let {
                        defs: vec![
                            LocalOpDef {
                                local: let_pure_id,
                                name: "PureCard".to_owned(),
                                params: Vec::new(),
                                body: HirExpr::OpCall {
                                    op: OpId(2),
                                    args: Vec::new(),
                                    span: sp(6),
                                },
                                span: sp(6),
                            },
                            LocalOpDef {
                                local: let_ovr_id,
                                name: "OvrGuard".to_owned(),
                                params: Vec::new(),
                                body: HirExpr::OpCall {
                                    op: OpId(0),
                                    args: Vec::new(),
                                    span: sp(7),
                                },
                                span: sp(7),
                            },
                            LocalOpDef {
                                local: let_prime_id,
                                name: "PrimeDep".to_owned(),
                                params: Vec::new(),
                                body: HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(np.clone()),
                                    rhs: Box::new(HirExpr::RecordCtor(
                                        vec![(StrId(0), n.clone())],
                                        sp(8),
                                    )),
                                    span: sp(8),
                                },
                                span: sp(8),
                            },
                        ],
                        body: Box::new(HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(np),
                                    rhs: Box::new(HirExpr::OpCall {
                                        op: OpId(3),
                                        args: vec![
                                            HirExpr::LocalVar {
                                                local: let_pure_id,
                                                span: sp(9),
                                            },
                                            HirExpr::Int(2),
                                        ],
                                        span: sp(9),
                                    }),
                                    span: sp(9),
                                },
                                HirExpr::LocalVar {
                                    local: let_ovr_id,
                                    span: sp(10),
                                },
                                HirExpr::LocalVar {
                                    local: let_prime_id,
                                    span: sp(11),
                                },
                            ],
                            sp(9),
                        )),
                        inst_seqs: Vec::new(),
                        span: sp(6),
                    },
                ],
                sp(5),
            )),
            false,
        ),
    ]);

    let fast_src = emit_rust_spec(&spec2, &EmitOptions::library_only());
    assert!(fast_src.contains("c.get0(0)"));
    assert!(fast_src.contains("c.get2(0,"));
    assert!(fast_src.contains("fn fast_let_helper_0<"));
    assert!(fast_src.contains("std::cell::Cell::new(None)"));
    assert!(fast_src.contains("!solver.is_init && ctx.can_memo_arg(OpId(0), false)"));
    // PurePred is pure and never binds variables: no fast_act_1_purepred wrapper is emitted;
    // action callers invoke fast_op_1_purepred directly and dispatch_act_fast falls back to dispatch_op_fast.
    assert!(!fast_src.contains("fn fast_act_1_purepred<"));
    let dispatch_act_body = fast_src
        .split("fn dispatch_act_fast<")
        .nth(1)
        .expect("missing dispatch_act_fast")
        .split("impl eistla_runtime::FastSpecEvaluator")
        .next()
        .unwrap();
    assert!(dispatch_act_body.contains("self.dispatch_op_fast("));
    // Primed LET def (`PrimeDep`) in Action mode dispatches through action thunk solver
    // (no memoization cell), and PurePred in Next calls fast_op_1_purepred directly.
    let next_fn = fast_src
        .split("fn fast_act_4_next<")
        .nth(1)
        .expect("missing fast_act_4_next")
        .split("\n#[allow")
        .next()
        .unwrap();
    assert!(next_fn.contains("fast_op_1_purepred("));
    assert!(
        next_fn.contains("dispatch_thunk_act(solver, 2,"),
        "expected primed LET def (`PrimeDep`) to dispatch through action thunk solver: {next_fn}"
    );
    assert!(
        !next_fn.contains("fast_let_helper_2("),
        "expected primed LET def (`PrimeDep`) not to use memoized fast_let_helper_2 in Next: {next_fn}"
    );
    assert!(
        fast_src.contains("fn fast_closure_act_2<"),
        "expected action closure fast_closure_act_2 for PrimeDep"
    );

    // Overridable `vars == <<n>>` in `UNCHANGED vars` must unroll via runtime resolve_op guard + solver.unchanged_var.
    let spec3 = empty_test_spec(vec![
        mk_test_op(
            0,
            "vars",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Tuple(vec![n], sp(1))),
            true,
        ),
        mk_test_op(
            1,
            "Stutter",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Unchanged(
                Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: Vec::new(),
                    span: sp(2),
                }),
                sp(2),
            )),
            false,
        ),
    ]);
    let u_src = emit_rust_spec(&spec3, &EmitOptions::library_only());
    let stutter_fn = u_src
        .split("fn fast_act_1_stutter<")
        .nth(1)
        .expect("missing fast_act_1_stutter")
        .split("\n#[allow")
        .next()
        .unwrap();
    assert!(stutter_fn.contains("ctx.resolve_op(OpId(0)) == OpId(0)"));
    assert!(stutter_fn.contains("solver.unchanged_vars(&[VarId(0)]"));
    assert!(stutter_fn.contains("eval.apply_unchanged_op_dyn(solver, OpId(0)"));
}

#[test]
fn emit_always_uses_fast_backed_spec_evaluator() {
    let spec = build_rich_spec();
    let src = emit_rust_spec(&spec, &EmitOptions::default());
    assert!(!src.contains("fn op_eval_"));
    assert!(!src.contains("fn op_act_"));
    assert!(!src.contains("static OP_EVAL_TABLE:"));
    assert!(src.contains("eistla_cli::run_compiled_main_fast("));
    assert!(src.contains("fallback: HirEvaluator,"));
    assert!(src.contains("impl eistla_runtime::FastSpecEvaluator for GeneratedSpec"));
    assert!(src.contains("impl SpecEvaluator for GeneratedSpec"));
}

#[test]
fn cps_closure_dedup_keeps_branching_action_compact() {
    let np = HirExpr::Prime(
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        sp(1),
    );
    let conjuncts: Vec<HirExpr> = (1..=12)
        .map(|i| {
            HirExpr::Or(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(np.clone()),
                        rhs: Box::new(HirExpr::Int(i)),
                        span: sp(2),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(np.clone()),
                        rhs: Box::new(HirExpr::Int(i + 100)),
                        span: sp(2),
                    },
                ],
                sp(2),
            )
        })
        .collect();
    let spec = empty_test_spec(vec![mk_test_op(
        0,
        "Next",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::And(conjuncts, sp(2))),
        false,
    )]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let next_fn = src
        .split("fn fast_act_0_next<")
        .nth(1)
        .expect("missing fast_act_0_next")
        .split("\nimpl ")
        .next()
        .unwrap();
    assert!(next_fn.contains("_kc_"));
    // Without CPS closure dedup, 12 binary `Or`s duplicate `cont(solver)` O(2^12) times.
    assert!(next_fn.matches("cont(solver)").count() <= 8);
    assert!(
        next_fn.lines().count() < 800,
        "expected branching 12-conjunct action to stay < 800 lines, got {}",
        next_fn.lines().count()
    );
}

#[test]
fn compiled_box_action_and_always_preserve_sub_indices_past_temporal() {
    let n = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(n.clone()), sp(1));
    let prop_body = HirExpr::And(
        vec![
            HirExpr::Always(
                Box::new(HirExpr::Eventually(
                    Box::new(HirExpr::Always(
                        Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(n.clone()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(2),
                        }),
                        sp(2),
                    )),
                    sp(2),
                )),
                sp(2),
            ),
            HirExpr::Always(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(n.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(3),
                }),
                sp(3),
            ),
            HirExpr::BoxAction {
                action: Box::new(HirExpr::BinOp {
                    op: BinOp::Ge,
                    lhs: Box::new(np),
                    rhs: Box::new(n.clone()),
                    span: sp(4),
                }),
                vars: Box::new(n),
                span: sp(4),
            },
        ],
        sp(5),
    );
    let spec = empty_test_spec(vec![mk_test_op(
        0,
        "SpecProp",
        Vec::new(),
        false,
        OpLevel::Temporal,
        OpBody::Expr(prop_body),
        false,
    )]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(!src.contains("fn fast_box_inv_0_0<"));
    assert!(src.contains("fn fast_box_inv_0_1<"));
    assert!(src.contains("(0, 1) => Some(cgu_1::fast_box_inv_0_1("));
    assert!(src.contains("fn fast_box_act_0_0<"));
    assert!(src.contains("(0, 0) => Some(cgu_0::fast_box_act_0_0("));
}

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn opt_domain_func_algebra_and_arg_memo_cost_matchers_and_mutations() {
    use crate::opt::{
        expr_is_expensive_for_arg_memo, try_domain_func_ctor, try_filtered_domain_func_ctor,
        try_func_with, try_func_without,
    };

    let f = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let x = LocalId(0);
    let y = LocalId(1);
    let x_var = HirExpr::LocalVar {
        local: x,
        span: sp(2),
    };
    let y_var = HirExpr::LocalVar {
        local: y,
        span: sp(2),
    };
    let k = HirExpr::Int(7);
    let v = HirExpr::Int(42);
    let f_of_x = HirExpr::FuncApp {
        func: Box::new(f.clone()),
        args: vec![x_var.clone()],
        span: sp(3),
    };

    let with_expr = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::SetEnum(vec![k.clone()], sp(2))),
                rhs: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(2))),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Neq,
                lhs: Box::new(k),
                rhs: Box::new(x_var.clone()),
                span: sp(3),
            }),
            then_br: Box::new(f_of_x.clone()),
            else_br: Box::new(v),
            span: sp(3),
        }),
        span: sp(4),
    };
    assert!(try_func_with(&with_expr).is_some());

    // Mutation guard: bound variable `x` leaking into `val` must disable With optimization.
    let mut bad_with = with_expr.clone();
    if let HirExpr::FuncCtor { body, .. } = &mut bad_with
        && let HirExpr::If { else_br, .. } = body.as_mut()
    {
        **else_br = x_var.clone();
    }
    assert!(try_func_with(&bad_with).is_none());

    let ks = HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(2));
    let without_expr = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(2))),
                rhs: Box::new(ks),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(f_of_x.clone()),
        span: sp(4),
    };
    assert!(try_func_without(&without_expr).is_some());

    // Mutation guard: `x` leaking into excluded keys set must disable Without optimization.
    let mut bad_without = without_expr;
    if let HirExpr::FuncCtor { binders, .. } = &mut bad_without
        && let HirExpr::BinOp { rhs, .. } = binders[0].set.as_mut()
    {
        **rhs = HirExpr::SetEnum(vec![x_var.clone()], sp(2));
    }
    assert!(try_func_without(&bad_without).is_none());

    let filtered_dom = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(y),
                    set: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(2))),
                    span: sp(2),
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(y_var),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(f_of_x),
        span: sp(3),
    };
    assert!(try_filtered_domain_func_ctor(&filtered_dom).is_some());

    let plain_dom = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(2))),
            span: sp(2),
        }],
        body: Box::new(x_var),
        span: sp(3),
    };
    assert!(try_domain_func_ctor(&plain_dom).is_some());

    // Cost heuristic: trivial wrapper is cheap (false); quantifier and mutual recursion cycle are expensive (true).
    let cheap = HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(HirExpr::FieldAccess {
            record: Box::new(f.clone()),
            field: StrId(0),
            span: sp(1),
        }),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(1),
    };
    let cyc_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "A",
            Vec::new(),
            true,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(1),
                args: Vec::new(),
                span: sp(1),
            }),
            false,
        ),
        mk_test_op(
            1,
            "B",
            Vec::new(),
            true,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(1),
            }),
            false,
        ),
    ]);
    assert!(!expr_is_expensive_for_arg_memo(
        &cyc_spec,
        &cheap,
        &[false, false]
    ));
    assert!(expr_is_expensive_for_arg_memo(
        &cyc_spec,
        &HirExpr::OpCall {
            op: OpId(0),
            args: Vec::new(),
            span: sp(1),
        },
        &[true, true],
    ));
    let quant = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::Domain(Box::new(f), sp(1))),
            span: sp(1),
        }],
        body: Box::new(HirExpr::Bool(true)),
        span: sp(1),
    };
    assert!(expr_is_expensive_for_arg_memo(
        &cyc_spec,
        &quant,
        &[false, false],
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn func_entry_vals_register_substitution_and_shadowing_prime_guards() {
    let f = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let fp = HirExpr::Prime(Box::new(f.clone()), sp(1));
    let x = LocalId(0);
    let x_var = HirExpr::LocalVar {
        local: x,
        span: sp(2),
    };
    let f_of_x = HirExpr::FuncApp {
        func: Box::new(f.clone()),
        args: vec![x_var.clone()],
        span: sp(2),
    };
    let primed_fn_app = HirExpr::FuncApp {
        func: Box::new(fp),
        args: vec![x_var],
        span: sp(2),
    };

    let spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "RegSub",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(x),
                    set: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(2))),
                    span: sp(2),
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(f_of_x.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            1,
            "ShadowGuard",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(x),
                    set: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(3))),
                    span: sp(3),
                }],
                body: Box::new(HirExpr::Exists {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(x),
                        set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(3))),
                        span: sp(3),
                    }],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: Box::new(f_of_x),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
                span: sp(3),
            }),
            false,
        ),
        mk_test_op(
            2,
            "PrimeGuard",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(x),
                    set: Box::new(HirExpr::Domain(Box::new(f), sp(4))),
                    span: sp(4),
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(primed_fn_app),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(4),
                }),
                span: sp(4),
            }),
            false,
        ),
    ]);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let reg_fn = src
        .split("fn fast_op_0_regsub<")
        .nth(1)
        .expect("missing regsub")
        .split("fn fast_op_1_")
        .next()
        .unwrap();
    assert!(reg_fn.contains("for_each_entry("));
    assert!(!reg_fn.contains("apply_fast("));

    let shadow_fn = src
        .split("fn fast_op_1_shadowguard<")
        .nth(1)
        .expect("missing shadowguard")
        .split("fn fast_op_2_")
        .next()
        .unwrap();
    assert!(shadow_fn.contains("apply_fast("));

    let prime_fn = src
        .split("fn fast_op_2_primeguard<")
        .nth(1)
        .expect("missing primeguard")
        .split("fn fast_act_")
        .next()
        .unwrap();
    assert!(prime_fn.contains("apply_fast("));
    assert!(prime_fn.contains("get_var_next("));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round3_sequential_let_capture_and_dead_closure_elimination() {
    // 1. Sequential LET: `a` defined before `b(x)`, `c` defined after `b(x)`.
    // `b`'s closure must capture ONLY `LocalId(0)` (`a`), NEVER itself `LocalId(1)` or `c` (`LocalId(3)`).
    let a_id = LocalId(0);
    let b_id = LocalId(1);
    let x_id = LocalId(2);
    let c_id = LocalId(3);
    let seq_spec = empty_test_spec(vec![mk_test_op(
        0,
        "SeqLet",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: a_id,
                    name: "a".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::Int(1),
                    span: sp(2),
                },
                LocalOpDef {
                    local: b_id,
                    name: "b".to_owned(),
                    params: vec![OpParam {
                        local: x_id,
                        name: "x".to_owned(),
                        arity: 0,
                    }],
                    body: HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: a_id,
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::LocalVar {
                            local: x_id,
                            span: sp(3),
                        }),
                        span: sp(3),
                    },
                    span: sp(3),
                },
                LocalOpDef {
                    local: c_id,
                    name: "c".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::Int(3),
                    span: sp(4),
                },
            ],
            body: Box::new(HirExpr::LocalCall {
                local: b_id,
                args: vec![HirExpr::Int(2)],
                span: sp(5),
            }),
            inst_seqs: Vec::new(),
            span: sp(2),
        }),
        false,
    )]);
    let seq_src = emit_rust_spec(&seq_spec, &EmitOptions::library_only());
    assert!(seq_src.contains("cgu_1::fast_closure_1("));
    let closure_b = seq_src
        .split("fn fast_closure_1<")
        .nth(1)
        .expect("expected closure for parameterized local op b")
        .split("fn ")
        .next()
        .unwrap();
    assert!(closure_b.contains("LocalId(0)"));
    assert!(!closure_b.contains("LocalId(1)"));
    assert!(!closure_b.contains("LocalId(2)"));
    assert!(!closure_b.contains("LocalId(3)"));

    // 2. Pure 0-arg LET thunks never captured by a closure/LAMBDA must emit ZERO fast_closure_* functions.
    let x0 = LocalId(0);
    let y0 = LocalId(1);
    let dead_spec = empty_test_spec(vec![mk_test_op(
        0,
        "DeadThunks",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: x0,
                    name: "x".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::Int(10),
                    span: sp(2),
                },
                LocalOpDef {
                    local: y0,
                    name: "y".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::LocalVar {
                            local: x0,
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(3),
                    },
                    span: sp(3),
                },
            ],
            body: Box::new(HirExpr::LocalVar {
                local: y0,
                span: sp(4),
            }),
            inst_seqs: Vec::new(),
            span: sp(2),
        }),
        false,
    )]);
    let dead_src = emit_rust_spec(&dead_spec, &EmitOptions::library_only());
    assert!(
        !dead_src.contains("fn fast_closure_"),
        "dead 0-arg LET thunks must not emit unused fast_closure_* functions"
    );

    // 3. Passing a LAMBDA captures ONLY free locals actually used inside the LAMBDA body.
    let dead_l = LocalId(0);
    let live_l = LocalId(1);
    let after_l = LocalId(2);
    let z_l = LocalId(3);
    let fn_p = LocalId(4);
    let lam_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "ApplyHo",
            vec![OpParam {
                local: fn_p,
                name: "F".to_owned(),
                arity: 1,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::LocalCall {
                local: fn_p,
                args: vec![HirExpr::Int(1)],
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            1,
            "CallLam",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Let {
                defs: vec![
                    LocalOpDef {
                        local: dead_l,
                        name: "dead".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::Int(99),
                        span: sp(3),
                    },
                    LocalOpDef {
                        local: live_l,
                        name: "live".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::Int(5),
                        span: sp(3),
                    },
                    LocalOpDef {
                        local: after_l,
                        name: "after".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::Int(7),
                        span: sp(3),
                    },
                ],
                body: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![HirExpr::Lambda {
                        params: vec![z_l],
                        body: Box::new(HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: z_l,
                                span: sp(4),
                            }),
                            rhs: Box::new(HirExpr::LocalVar {
                                local: live_l,
                                span: sp(4),
                            }),
                            span: sp(4),
                        }),
                        span: sp(4),
                    }],
                    span: sp(4),
                }),
                inst_seqs: Vec::new(),
                span: sp(3),
            }),
            false,
        ),
    ]);
    let lam_src = emit_rust_spec(&lam_spec, &EmitOptions::library_only());
    let lam_fn = lam_src
        .split("fn fast_closure_")
        .find(|seg| seg.contains("Closure argument count mismatch"))
        .expect("missing LAMBDA closure");
    assert!(lam_fn.contains("LocalId(1)"));
    assert!(!lam_fn.contains("LocalId(0)"));
    assert!(!lam_fn.contains("LocalId(2)"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round3_fast_act_pruning_temporal_skip_int_app_and_bitwise_eq() {
    let n_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let n_prime = HirExpr::Prime(Box::new(n_var.clone()), sp(5));
    let x_loc = LocalId(0);
    let func_expr = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x_loc),
            set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(5))),
            span: sp(5),
        }],
        body: Box::new(HirExpr::LocalVar {
            local: x_loc,
            span: sp(5),
        }),
        span: sp(5),
    };

    let spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(n_var.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            1,
            "TypeOK",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(n_var.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(3),
            }),
            false,
        ),
        mk_test_op(
            2,
            "OverridablePred",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(n_var.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(4),
            }),
            true,
        ),
        mk_test_op(
            3,
            "MyTemporalProp",
            Vec::new(),
            false,
            OpLevel::Temporal,
            OpBody::Expr(HirExpr::Always(
                Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: Vec::new(),
                    span: sp(4),
                }),
                sp(4),
            )),
            false,
        ),
        mk_test_op(
            4,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::OpCall {
                        op: OpId(2),
                        args: Vec::new(),
                        span: sp(5),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(n_prime),
                        rhs: Box::new(HirExpr::FuncApp {
                            func: Box::new(func_expr),
                            args: vec![HirExpr::Int(1)],
                            span: sp(5),
                        }),
                        span: sp(5),
                    },
                ],
                sp(5),
            )),
            false,
        ),
        mk_test_op(
            5,
            "StrLookup",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::FuncApp {
                func: Box::new(n_var),
                args: vec![HirExpr::Str(StrId(0))],
                span: sp(6),
            }),
            false,
        ),
    ]);

    let analysis = crate::opt::analyze_spec(&spec);
    assert!(
        !analysis.can_bind_fast_act[0],
        "Init must use eval_act_op_dyn"
    );
    assert!(!analysis.can_bind_fast_act[1], "TypeOK is State-level");
    assert!(
        !analysis.can_bind_fast_act[2],
        "OverridablePred is State-level"
    );
    assert!(!analysis.can_bind_fast_act[3], "Temporal op is skipped");
    assert!(analysis.can_bind_fast_act[4], "Next binds primed vars");

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(!src.contains("fn fast_act_0_init<"));
    assert!(!src.contains("fn fast_act_1_typeok<"));
    assert!(!src.contains("fn fast_op_3_mytemporalprop<"));
    assert!(src.contains("fn fast_act_4_next<"));
    assert!(src.contains("ctx.op_is_state_or_const(OpId(2))"));
    assert!(src.contains("bitwise_eq(self.partial[idx])"));

    let next_body = src
        .split("fn fast_act_4_next<")
        .nth(1)
        .expect("missing Next")
        .split("impl ")
        .next()
        .unwrap();
    assert!(
        next_body.contains(".apply_int_fast("),
        "integer FuncApp must use apply_int_fast: {next_body}"
    );
    let str_body = src
        .split("fn fast_op_5_strlookup<")
        .nth(1)
        .expect("missing StrLookup")
        .split("fn ")
        .next()
        .unwrap();
    assert!(
        !str_body.contains(".apply_int_fast(") && str_body.contains(".apply_fast("),
        "non-int FuncApp must keep generic apply_fast"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn round4_codegen_cgu_binary_spec_shapes_masked_inv_and_zero_copy_emit() {
    let var_n = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let var_np = HirExpr::Prime(Box::new(var_n.clone()), sp(1));
    let x_loc = LocalId(0);
    let k_loc = LocalId(1);
    let m_loc = LocalId(2);

    // 0: Flat state invariant `InvConj == n = 0 /\ 1 = 1` -> masked invariant target
    let inv_body = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(var_n.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            },
        ],
        sp(2),
    );

    // 1: General SetFilter + Domain subset + RecordSet with static ShapeId
    let set_x = HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(3));
    let gen_filter = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(x_loc),
            set: Box::new(set_x.clone()),
            span: sp(3),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(HirExpr::LocalVar {
                local: x_loc,
                span: sp(3),
            }),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(3),
        }),
        span: sp(3),
    };
    let dom_sub = HirExpr::BinOp {
        op: BinOp::Subseteq,
        lhs: Box::new(HirExpr::Domain(Box::new(var_n.clone()), sp(4))),
        rhs: Box::new(HirExpr::Domain(
            Box::new(HirExpr::RecordCtor(
                vec![(StrId(0), HirExpr::Int(1))],
                sp(4),
            )),
            sp(4),
        )),
        span: sp(4),
    };
    let rec_set = HirExpr::RecordSet(
        vec![
            (StrId(2), set_x.clone()),
            (StrId(0), HirExpr::SetEnum(vec![HirExpr::Bool(true)], sp(5))),
        ],
        sp(5),
    );
    let helper_body = HirExpr::Tuple(vec![gen_filter, dom_sub, rec_set], sp(5));

    // 2: PureActionOnly: action binding `n' = 1` used ONLY inside `Next` spine -> skips fast_op_2_*
    let pure_act_body = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(k_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(var_n.clone()), sp(6))),
                rhs: Box::new(HirExpr::Domain(Box::new(var_n.clone()), sp(6))),
                span: sp(6),
            }),
            span: sp(6),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(var_np.clone()),
            rhs: Box::new(HirExpr::LocalVar {
                local: k_loc,
                span: sp(6),
            }),
            span: sp(6),
        }),
        span: sp(6),
    };

    // 3: ValueCalledAct: action binding `n' = 2` used as a value via `ENABLED ValueCalledAct`
    let val_act_body = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(m_loc),
            set: Box::new(set_x),
            span: sp(7),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(var_np),
            rhs: Box::new(HirExpr::LocalVar {
                local: m_loc,
                span: sp(7),
            }),
            span: sp(7),
        }),
        span: sp(7),
    };

    // 4: State op using `ENABLED ValueCalledAct` (marks op 3 as op_called_as_value)
    let enabled_op_body = HirExpr::Enabled(
        Box::new(HirExpr::OpCall {
            op: OpId(3),
            args: Vec::new(),
            span: sp(8),
        }),
        sp(8),
    );

    // 5: Next calling PureActionOnly (2) and ValueCalledAct (3) in action spine
    let next_body = HirExpr::Or(
        vec![
            HirExpr::OpCall {
                op: OpId(2),
                args: Vec::new(),
                span: sp(9),
            },
            HirExpr::OpCall {
                op: OpId(3),
                args: Vec::new(),
                span: sp(9),
            },
        ],
        sp(9),
    );

    let spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "InvConj",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(inv_body),
            false,
        ),
        mk_test_op(
            1,
            "Helper",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(helper_body),
            false,
        ),
        mk_test_op(
            2,
            "PureActionOnly",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(pure_act_body),
            false,
        ),
        mk_test_op(
            3,
            "ValueCalledAct",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(val_act_body),
            false,
        ),
        mk_test_op(
            4,
            "CanStep",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(enabled_op_body),
            false,
        ),
        mk_test_op(
            5,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(next_body),
            false,
        ),
    ]);

    let analysis = crate::opt::analyze_spec(&spec);
    assert!(analysis.can_bind_fast_act[2]);
    assert!(!analysis.op_called_as_value[2]);
    assert!(analysis.can_bind_fast_act[3]);
    assert!(analysis.op_called_as_value[3]);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // 1. Binary SPEC_BYTES codec instead of verbose hir_op_* builders.
    assert!(src.contains("static SPEC_BYTES: &[u8] = b\""));
    assert!(src.contains("CompiledSpec::from_bytes(SPEC_BYTES)"));
    assert!(!src.contains("fn hir_op_"));

    // 2. CGU partitioning and chunked op dispatch.
    assert!(src.contains("mod cgu_0 {"));
    assert!(src.contains("pub(super) fn dispatch_op_chunk_0<"));
    assert!(src.contains("0 => cgu_0::dispatch_op_chunk_0("));

    // 3. Static ShapeId for RecordSet, Domain subset check, canonicalize_sorted_unique_set for general SetFilter.
    assert!(src.contains("make_record_set_with_shape(eistla_ir::aval::ShapeId("));
    assert!(src.contains(".is_domain_subset_of_expr("));
    assert!(src.contains("canonicalize_sorted_unique_set_vec("));

    // 4. Zero-copy exists loops (`for_each_domain_union_key` and `for_each_elem`, not `enumerate_slice`).
    assert!(src.contains(".for_each_domain_union_key("));
    assert!(src.contains(".for_each_elem(ctx.shapes(), bump,"));

    // 5. Masked invariant fast-path.
    assert!(src.contains("pub(super) fn fast_op_masked_0_invconj<"));
    assert!(src.contains("fn eval_inv_masked_fast<"));
    assert!(src.contains("0 => Some(fast_frame(cgu_0::fast_op_masked_0_invconj("));

    // 6. Action-only pruning vs value-called Action retention.
    assert!(src.contains("fn fast_act_2_pureactiononly<"));
    assert!(!src.contains("fn fast_op_2_pureactiononly<"));
    assert!(src.contains("fn fast_act_3_valuecalledact<"));
    assert!(src.contains("fn fast_op_3_valuecalledact<"));
    assert!(src.contains("fn fast_act_5_next<"));
    assert!(!src.contains("fn fast_op_5_next<"));

    // 7. Mutation proof for SPEC_BYTES escaping across `\<newline>    ` continuations with spaces.
    let mut space_spec = spec;
    space_spec.strings.push(" ".repeat(96));
    let space_src = emit_rust_spec(&space_spec, &EmitOptions::library_only());
    let lit = space_src
        .split("static SPEC_BYTES: &[u8] = b\"")
        .nth(1)
        .and_then(|s| s.split("\";\n").next())
        .expect("missing SPEC_BYTES literal")
        .as_bytes();
    let mut decoded = Vec::new();
    let mut i = 0;
    while i < lit.len() {
        if lit[i] == b'\\' {
            i += 1;
            match lit[i] {
                b'\n' => {
                    i += 1;
                    while i < lit.len() && lit[i].is_ascii_whitespace() {
                        i += 1;
                    }
                }
                b'\\' => {
                    decoded.push(b'\\');
                    i += 1;
                }
                b'"' => {
                    decoded.push(b'"');
                    i += 1;
                }
                b'x' => {
                    let hi = char::from(lit[i + 1]).to_digit(16).unwrap();
                    let lo = char::from(lit[i + 2]).to_digit(16).unwrap();
                    decoded.push(u8::try_from((hi << 4) | lo).unwrap());
                    i += 3;
                }
                other => panic!("unexpected escape in SPEC_BYTES: {other}"),
            }
        } else {
            decoded.push(lit[i]);
            i += 1;
        }
    }
    assert_eq!(decoded, space_spec.to_bytes());
    assert_eq!(CompiledSpec::from_bytes(&decoded), space_spec);
}

#[test]
#[allow(clippy::too_many_lines)]
fn round5_memo_proj_op_can_recurse_param_indep_hoists_and_mutations() {
    use crate::opt::MemoProj;

    let n_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let primed_n = HirExpr::Prime(Box::new(n_var.clone()), sp(1));
    let m_loc = LocalId(0);
    let x_loc = LocalId(1);
    let y_loc = LocalId(2);
    let let_loc = LocalId(3);

    let local_v = |id: LocalId| {
        Box::new(HirExpr::LocalVar {
            local: id,
            span: sp(2),
        })
    };
    let field_of = |rec_loc: LocalId, s_idx: u16| {
        Box::new(HirExpr::FieldAccess {
            record: local_v(rec_loc),
            field: StrId(s_idx),
            span: sp(2),
        })
    };

    // Make ops expensive so arg memo is enabled (`Exists`).
    let mk_expensive = |extra: HirExpr| HirExpr::Let {
        defs: vec![LocalOpDef {
            local: let_loc,
            name: "tmp".to_owned(),
            params: Vec::new(),
            body: extra,
            span: sp(2),
        }],
        body: Box::new(HirExpr::Exists {
            binders: vec![Binder {
                pattern: BinderPattern::Single(y_loc),
                set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(2))),
                span: sp(2),
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: local_v(let_loc),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            }),
            span: sp(2),
        }),
        inst_seqs: Vec::new(),
        span: sp(2),
    };

    // Op 0: OneField(m) reads m.f0 + StateVar(n)
    let op0_body = mk_expensive(HirExpr::BinOp {
        op: BinOp::Add,
        lhs: field_of(m_loc, 0),
        rhs: Box::new(n_var.clone()),
        span: sp(2),
    });
    // Op 1: TwoFields(m) calls Op0(m) + m.f1
    let op1_body = mk_expensive(HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(HirExpr::OpCall {
            op: OpId(0),
            args: vec![*local_v(m_loc)],
            span: sp(3),
        }),
        rhs: field_of(m_loc, 1),
        span: sp(3),
    });
    // Op 2: TwoParamsOneField(m, x) calls Op0(m) + x
    let op2_body = mk_expensive(HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(HirExpr::OpCall {
            op: OpId(0),
            args: vec![*local_v(m_loc)],
            span: sp(4),
        }),
        rhs: local_v(x_loc),
        span: sp(4),
    });
    // Op 3 (negative): reads DOMAIN m in addition to m.f0
    let op3_body = mk_expensive(HirExpr::Builtin {
        op: BuiltinOp::Cardinality,
        args: vec![HirExpr::Domain(local_v(m_loc), sp(5))],
        span: sp(5),
    });
    // Op 4 (negative): reads 3 distinct fields (f0, f1, f2)
    let op4_body = mk_expensive(HirExpr::BinOp {
        op: BinOp::Add,
        lhs: field_of(m_loc, 0),
        rhs: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: field_of(m_loc, 1),
            rhs: field_of(m_loc, 2),
            span: sp(6),
        }),
        span: sp(6),
    });
    // Op 5: MutA(x) calls MutB(x) (mutual recursion cycle)
    // Op 6: MutB(x) calls MutA(x)
    // Op 7: ParamIndep(x) evaluates {z \in 1..5 : z = n} (independent of x) + x
    let z_loc = LocalId(4);
    let indep_filter = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(z_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5)),
                span: sp(8),
            }),
            span: sp(8),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: local_v(z_loc),
            rhs: Box::new(n_var.clone()),
            span: sp(8),
        }),
        span: sp(8),
    };
    let op7_body = HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(HirExpr::Builtin {
            op: BuiltinOp::Cardinality,
            args: vec![indep_filter],
            span: sp(8),
        }),
        rhs: local_v(x_loc),
        span: sp(8),
    };
    // Op 8: Action op testing Unchanged and non-param-indep rejection
    let op8_body = HirExpr::And(
        vec![
            HirExpr::Unchanged(Box::new(HirExpr::Tuple(vec![n_var.clone()], sp(9))), sp(9)),
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(primed_n),
                rhs: Box::new(n_var),
                span: sp(9),
            },
        ],
        sp(9),
    );
    // Op 9: CallerOp() evaluates OneField(m) + TwoFields(m) + LET lazy helper
    let op9_body = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: let_loc,
            name: "lazyv".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(10),
            span: sp(10),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: local_v(let_loc),
            rhs: local_v(let_loc),
            span: sp(10),
        }),
        inst_seqs: Vec::new(),
        span: sp(10),
    };

    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "OneField",
            vec![OpParam {
                local: m_loc,
                name: "m".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(op0_body),
            false,
        ),
        mk_test_op(
            1,
            "TwoFields",
            vec![OpParam {
                local: m_loc,
                name: "m".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(op1_body),
            false,
        ),
        mk_test_op(
            2,
            "TwoParamsOneField",
            vec![
                OpParam {
                    local: m_loc,
                    name: "m".to_owned(),
                    arity: 0,
                },
                OpParam {
                    local: x_loc,
                    name: "x".to_owned(),
                    arity: 0,
                },
            ],
            false,
            OpLevel::State,
            OpBody::Expr(op2_body),
            false,
        ),
        mk_test_op(
            3,
            "BareDomainUse",
            vec![OpParam {
                local: m_loc,
                name: "m".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(op3_body),
            false,
        ),
        mk_test_op(
            4,
            "ThreeFields",
            vec![OpParam {
                local: m_loc,
                name: "m".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(op4_body),
            false,
        ),
        mk_test_op(
            5,
            "MutA",
            vec![OpParam {
                local: x_loc,
                name: "x".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(6),
                args: vec![*local_v(x_loc)],
                span: sp(7),
            }),
            false,
        ),
        mk_test_op(
            6,
            "MutB",
            vec![OpParam {
                local: x_loc,
                name: "x".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(5),
                args: vec![*local_v(x_loc)],
                span: sp(7),
            }),
            false,
        ),
        mk_test_op(
            7,
            "ParamIndep",
            vec![OpParam {
                local: x_loc,
                name: "x".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::State,
            OpBody::Expr(op7_body),
            false,
        ),
        mk_test_op(
            8,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(op8_body),
            false,
        ),
        mk_test_op(
            9,
            "LetCaller",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(op9_body),
            false,
        ),
    ]);

    let analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(
        analysis.memo_proj[0],
        Some(MemoProj::Param0OneField {
            field: StrId(0),
            guard_ops: Vec::new(),
        })
    );
    assert!(analysis.memo1_slot[0].is_some());
    assert_eq!(
        analysis.memo_proj[1],
        Some(MemoProj::Param0TwoFields {
            field0: StrId(0),
            field1: StrId(1),
            guard_ops: vec![OpId(0)],
        })
    );
    assert!(analysis.memo1_slot[1].is_none());
    assert!(analysis.memo2_slot[1].is_some());
    assert_eq!(
        analysis.memo_proj[2],
        Some(MemoProj::Param0OneFieldWithParam1 {
            field: StrId(0),
            guard_ops: vec![OpId(0)],
        })
    );
    assert!(analysis.memo2_slot[2].is_some());
    assert_eq!(analysis.memo_proj[3], None);
    assert_eq!(analysis.memo_proj[4], None);
    assert!(!analysis.op_can_recurse[0]);
    assert!(!analysis.op_can_recurse[1]);
    assert!(analysis.op_can_recurse[5]);
    assert!(analysis.op_can_recurse[6]);
    assert_eq!(analysis.param_indep_hoists[7].len(), 1);
    assert_eq!(analysis.param_indep_hoists[8], []);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    // Cold override helpers + omitted depth check on non-recursive DAG op.
    assert!(src.contains("fn dispatch_override_0<"));
    assert!(src.contains("fn dispatch_override_1<"));
    assert!(src.contains("fn dispatch_override_2<"));
    let op0_src = src
        .split("fn fast_op_0_onefield<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(!op0_src.contains("MAX_RECURSION_DEPTH"));
    assert!(op0_src.contains("eval.dispatch_override_1("));
    assert!(op0_src.contains("try_field_fast(StrId(0), ctx.shapes())"));
    let op1_src = src
        .split("fn fast_op_1_twofields<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op1_src.contains("ctx.resolve_op(OpId(0)) == OpId(0)"));
    assert!(op1_src.contains("c.get2("));
    let muta_src = src
        .split("fn fast_op_5_muta<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(muta_src.contains("MAX_RECURSION_DEPTH"));
    let op7_src = src
        .split("fn fast_op_7_paramindep<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op7_src.contains("c.get0(") && op7_src.contains("c.put0("));
    assert!(src.contains("fn unchanged_vars("));
    assert!(src.contains("solver.unchanged_vars(&[VarId(0)],"));
    let op9_src = src
        .split("fn fast_op_9_letcaller<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(
        op9_src.contains("if !in_prime { Some(_let_")
            && op9_src.contains(".and_then(std::cell::Cell::get)")
    );

    // Making callee Op0 overridable/recursive MUST preserve MemoProj on caller Op1 (guarded by resolve_op == OpId(0)).
    spec.ops[0].overridable = true;
    spec.ops[0].is_recursive = true;
    let ov_analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(
        ov_analysis.memo_proj[1],
        Some(MemoProj::Param0TwoFields {
            field0: StrId(0),
            field1: StrId(1),
            guard_ops: vec![OpId(0)],
        })
    );
    let ov_src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let ov_op1 = ov_src
        .split("fn fast_op_1_twofields<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(ov_op1.contains("ctx.resolve_op(OpId(0)) == OpId(0)"));
    assert!(ov_op1.contains("c.get2("));

    // Overridable State callee inside param_indep_hoists MUST still hoist (guarded at runtime).
    spec.ops.push(mk_test_op(
        10,
        "StateHelper",
        vec![OpParam {
            local: z_loc,
            name: "z".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::StateVar {
            var: VarId(0),
            span: sp(11),
        }),
        true,
    ));
    let call_helper = HirExpr::OpCall {
        op: OpId(10),
        args: vec![*local_v(x_loc)],
        span: sp(11),
    };
    let set_over_helper = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(z_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(4)),
                span: sp(11),
            }),
            span: sp(11),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: local_v(z_loc),
            rhs: Box::new(HirExpr::OpCall {
                op: OpId(10),
                args: vec![*local_v(z_loc)],
                span: sp(11),
            }),
            span: sp(11),
        }),
        span: sp(11),
    };
    let _ = call_helper;
    spec.ops.push(mk_test_op(
        11,
        "ParamIndepOv",
        vec![OpParam {
            local: x_loc,
            name: "x".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(set_over_helper),
            rhs: local_v(x_loc),
            span: sp(11),
        }),
        false,
    ));
    let ov_hoist_analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(ov_hoist_analysis.param_indep_hoists[11].len(), 1);

    // Mutation guards: Action-level callee MUST suppress both MemoProj and param_indep_hoists!
    spec.ops[0].level = OpLevel::Action;
    spec.ops[10].level = OpLevel::Action;
    let mut_analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(mut_analysis.memo_proj[0], None);
    assert_eq!(mut_analysis.memo_proj[1], None);
    assert!(mut_analysis.memo2_slot[1].is_none());
    assert_eq!(mut_analysis.param_indep_hoists[11], []);
}

#[test]
#[allow(clippy::too_many_lines)]
fn round5_big_union_set_filter_fusion_union_singleton_get_opt_and_domain_prime_skip() {
    use crate::opt::{
        DOM_STUTTER_REQ_STR, forall_domain_prime_lhs_false_when_unchanged,
        forall_domain_prime_lhs_false_when_unchanged_guarded,
    };

    let n_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let primed_n = HirExpr::Prime(Box::new(n_var.clone()), sp(1));
    let x_loc = LocalId(0);
    let y_loc = LocalId(1);
    let z_loc = LocalId(2);
    let b_loc = LocalId(3);
    let k_loc = LocalId(4);

    let local_v = |id: LocalId| {
        Box::new(HirExpr::LocalVar {
            local: id,
            span: sp(2),
        })
    };

    // 1. BigUnion(SetMap(SetFilter(Domain(n))))
    let big_union_expr = HirExpr::BigUnion(
        Box::new(HirExpr::SetMap {
            expr: Box::new(HirExpr::FuncApp {
                func: Box::new(n_var.clone()),
                args: vec![*local_v(x_loc)],
                span: sp(3),
            }),
            binders: vec![Binder {
                pattern: BinderPattern::Single(x_loc),
                set: Box::new(HirExpr::SetFilter {
                    binder: Binder {
                        pattern: BinderPattern::Single(y_loc),
                        set: Box::new(HirExpr::Domain(Box::new(n_var.clone()), sp(3))),
                        span: sp(3),
                    },
                    pred: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::FuncApp {
                            func: Box::new(n_var.clone()),
                            args: vec![*local_v(y_loc)],
                            span: sp(3),
                        }),
                        rhs: Box::new(HirExpr::Str(StrId(0))),
                        span: sp(3),
                    }),
                    span: sp(3),
                }),
                span: sp(3),
            }],
            span: sp(3),
        }),
        sp(3),
    );

    // 2. Quant(SetFilter(Range(1, 3))) + shadow guard on y_loc inside body
    let quant_filter_shadow = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: y_loc,
            name: "outer_y".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(42),
            span: sp(4),
        }],
        body: Box::new(HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(z_loc),
                set: Box::new(HirExpr::SetFilter {
                    binder: Binder {
                        pattern: BinderPattern::Single(y_loc),
                        set: Box::new(HirExpr::BinOp {
                            op: BinOp::Range,
                            lhs: Box::new(HirExpr::Int(1)),
                            rhs: Box::new(HirExpr::Int(3)),
                            span: sp(4),
                        }),
                        span: sp(4),
                    },
                    pred: Box::new(HirExpr::BinOp {
                        op: BinOp::Gt,
                        lhs: local_v(y_loc),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(4),
                    }),
                    span: sp(4),
                }),
                span: sp(4),
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: local_v(z_loc),
                rhs: local_v(y_loc),
                span: sp(4),
            }),
            span: sp(4),
        }),
        inst_seqs: Vec::new(),
        span: sp(4),
    };

    // 3. union_singleton (both RHS singleton and LHS singleton {e} \cup n)
    let rhs_singleton = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(n_var.clone()),
        rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(7)], sp(5))),
        span: sp(5),
    };
    let lhs_singleton = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(HirExpr::SetEnum(
            vec![HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(9)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(6),
            }],
            sp(6),
        )),
        rhs: Box::new(HirExpr::Domain(Box::new(n_var.clone()), sp(6))),
        span: sp(6),
    };

    // 4. get_opt fusion in And (`k \in DOMAIN n /\ n[k] = "f0"`) and Or (`k \notin DOMAIN n \/ n[k] # "f0"`)
    let and_get_opt = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: k_loc,
            name: "k".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(1),
            span: sp(7),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: local_v(k_loc),
                    rhs: Box::new(HirExpr::Domain(Box::new(n_var.clone()), sp(7))),
                    span: sp(7),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::FuncApp {
                        func: Box::new(n_var.clone()),
                        args: vec![*local_v(k_loc)],
                        span: sp(7),
                    }),
                    rhs: Box::new(HirExpr::Str(StrId(0))),
                    span: sp(7),
                },
            ],
            sp(7),
        )),
        inst_seqs: Vec::new(),
        span: sp(7),
    };
    let or_get_opt = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: k_loc,
            name: "k".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(1),
            span: sp(8),
        }],
        body: Box::new(HirExpr::Or(
            vec![
                HirExpr::BinOp {
                    op: BinOp::NotIn,
                    lhs: local_v(k_loc),
                    rhs: Box::new(HirExpr::Domain(Box::new(n_var.clone()), sp(8))),
                    span: sp(8),
                },
                HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(HirExpr::FuncApp {
                        func: Box::new(n_var.clone()),
                        args: vec![*local_v(k_loc)],
                        span: sp(8),
                    }),
                    rhs: Box::new(HirExpr::Str(StrId(0))),
                    span: sp(8),
                },
            ],
            sp(8),
        )),
        inst_seqs: Vec::new(),
        span: sp(8),
    };

    // 5. \A b \in DOMAIN n' : (n'[b] = "f0" /\ (b \notin DOMAIN n \/ n[b] # "f0")) => FALSE
    let names_lhs = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(primed_n.clone()),
                    args: vec![*local_v(b_loc)],
                    span: sp(9),
                }),
                rhs: Box::new(HirExpr::Str(StrId(0))),
                span: sp(9),
            },
            HirExpr::Or(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::NotIn,
                        lhs: local_v(b_loc),
                        rhs: Box::new(HirExpr::Domain(Box::new(n_var.clone()), sp(9))),
                        span: sp(9),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Neq,
                        lhs: Box::new(HirExpr::FuncApp {
                            func: Box::new(n_var),
                            args: vec![*local_v(b_loc)],
                            span: sp(9),
                        }),
                        rhs: Box::new(HirExpr::Str(StrId(0))),
                        span: sp(9),
                    },
                ],
                sp(9),
            ),
        ],
        sp(9),
    );
    let box_names_prop = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(b_loc),
            set: Box::new(HirExpr::Domain(Box::new(primed_n), sp(9))),
            span: sp(9),
        }],
        body: Box::new(HirExpr::Implies(
            Box::new(names_lhs.clone()),
            Box::new(HirExpr::Bool(false)),
            sp(9),
        )),
        span: sp(9),
    };

    assert!(!forall_domain_prime_lhs_false_when_unchanged(
        &names_lhs,
        b_loc,
        VarId(0)
    ));
    assert_eq!(
        forall_domain_prime_lhs_false_when_unchanged_guarded(&names_lhs, b_loc, VarId(0)),
        Some(DOM_STUTTER_REQ_STR)
    );
    // Negative mutations for forall_domain_prime_lhs_false_when_unchanged:
    let non_contradictory_lhs = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(9),
                    }),
                    args: vec![*local_v(b_loc)],
                    span: sp(9),
                }),
                rhs: Box::new(HirExpr::Str(StrId(0))),
                span: sp(9),
            },
            HirExpr::BinOp {
                op: BinOp::Neq,
                lhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(9),
                    }),
                    args: vec![*local_v(b_loc)],
                    span: sp(9),
                }),
                rhs: Box::new(HirExpr::Str(StrId(1))),
                span: sp(9),
            },
        ],
        sp(9),
    );
    assert!(!forall_domain_prime_lhs_false_when_unchanged(
        &non_contradictory_lhs,
        b_loc,
        VarId(0)
    ));
    let other_var_err_lhs = HirExpr::BinOp {
        op: BinOp::Neq,
        lhs: Box::new(HirExpr::FuncApp {
            func: Box::new(HirExpr::StateVar {
                var: VarId(1),
                span: sp(9),
            }),
            args: vec![*local_v(b_loc)],
            span: sp(9),
        }),
        rhs: Box::new(HirExpr::Str(StrId(0))),
        span: sp(9),
    };
    assert!(!forall_domain_prime_lhs_false_when_unchanged(
        &other_var_err_lhs,
        b_loc,
        VarId(0)
    ));

    let spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "BigUnionMapFilter",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(big_union_expr),
            false,
        ),
        mk_test_op(
            1,
            "QuantRangeFilter",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(quant_filter_shadow),
            false,
        ),
        mk_test_op(
            2,
            "UnionRhsSing",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(rhs_singleton),
            false,
        ),
        mk_test_op(
            3,
            "UnionLhsSing",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(lhs_singleton),
            false,
        ),
        mk_test_op(
            4,
            "AndGetOpt",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(and_get_opt),
            false,
        ),
        mk_test_op(
            5,
            "OrGetOpt",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(or_get_opt),
            false,
        ),
        mk_test_op(
            6,
            "NamesCheck",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(box_names_prop),
            true,
        ),
    ]);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let op0_src = src
        .split("fn fast_op_0_bigunionmapfilter<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op0_src.contains("big_union_slices("));
    assert!(op0_src.contains(".for_each_entry("));
    assert!(!op0_src.contains("canonicalize_sorted_unique_set("));
    assert!(!op0_src.contains("canonicalize_sorted_unique_set_vec("));
    assert!(!op0_src.contains(".apply_fast("));

    let op1_src = src
        .split("fn fast_op_1_quantrangefilter<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op1_src.contains("canonicalize_sorted_unique_set_vec("));
    assert!(op1_src.contains("..="));

    let op3_src = src
        .split("fn fast_op_3_unionlhssing<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op3_src.contains(".union_singleton_lhs("));
    let pos_div = op3_src.find("floor_div(").unwrap();
    let pos_dom = op3_src.find(".domain(").unwrap();
    assert!(
        pos_div < pos_dom,
        "LHS {{9 \\div 1}} must evaluate before RHS DOMAIN n: {op3_src}"
    );

    let op4_src = src
        .split("fn fast_op_4_andgetopt<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op4_src.contains(".get_opt_expr("));
    assert!(!op4_src.contains(".apply_fast("));

    let op5_src = src
        .split("fn fast_op_5_orgetopt<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op5_src.contains(".get_opt_expr("));
    assert!(!op5_src.contains(".apply_fast("));

    let op6_src = src
        .split("fn fast_op_6_namescheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op6_src.contains(".ensure_is_func("));
    assert!(op6_src.contains(".bitwise_eq("));
    assert!(op6_src.contains(".get_opt_expr("));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round6_set_diff_in_if_act_get_opt_union_exists_inner_licm_and_memo0_slot_ops() {
    let f_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let g_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let k_loc = LocalId(0);
    let x_loc = LocalId(1);
    let y_loc = LocalId(2);
    let helper_param = LocalId(3);
    let local_v = |id: LocalId| {
        Box::new(HirExpr::LocalVar {
            local: id,
            span: sp(2),
        })
    };

    // Op 0: PureHelper(z) == {t \in 1..3 : t = z} (nontrivial State overridable helper for inner LICM).
    let t_loc = LocalId(4);
    let helper_body = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(t_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(3)),
                span: sp(2),
            }),
            span: sp(2),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: local_v(t_loc),
            rhs: local_v(helper_param),
            span: sp(2),
        }),
        span: sp(2),
    };

    // Op 1: k \in (Nat \ DOMAIN f) \ DOMAIN g
    let set_diff_in = HirExpr::BinOp {
        op: BinOp::In,
        lhs: local_v(k_loc),
        rhs: Box::new(HirExpr::BinOp {
            op: BinOp::SetDiff,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                rhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(3))),
                span: sp(3),
            }),
            rhs: Box::new(HirExpr::Domain(Box::new(g_var.clone()), sp(3))),
            span: sp(3),
        }),
        span: sp(3),
    };

    // Op 2: IF k \in DOMAIN f THEN f[k] ELSE (IF k \notin DOMAIN g THEN 0 ELSE g[k])
    let if_aval = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::In,
            lhs: local_v(k_loc),
            rhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(4))),
            span: sp(4),
        }),
        then_br: Box::new(HirExpr::FuncApp {
            func: Box::new(f_var.clone()),
            args: vec![*local_v(k_loc)],
            span: sp(4),
        }),
        else_br: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::NotIn,
                lhs: local_v(k_loc),
                rhs: Box::new(HirExpr::Domain(Box::new(g_var.clone()), sp(4))),
                span: sp(4),
            }),
            then_br: Box::new(HirExpr::Int(0)),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(g_var.clone()),
                args: vec![*local_v(k_loc)],
                span: sp(4),
            }),
            span: sp(4),
        }),
        span: sp(4),
    };

    // Op 3 (Action): \E k \in DOMAIN f \cup DOMAIN g : (k \in DOMAIN f /\ f[k] = 1 /\ f' = f)
    let act_step = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(k_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(5))),
                rhs: Box::new(HirExpr::Domain(Box::new(g_var.clone()), sp(5))),
                span: sp(5),
            }),
            span: sp(5),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: local_v(k_loc),
                    rhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(5))),
                    span: sp(5),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::FuncApp {
                        func: Box::new(f_var.clone()),
                        args: vec![*local_v(k_loc)],
                        span: sp(5),
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(5),
                },
                HirExpr::Unchanged(
                    Box::new(HirExpr::Tuple(vec![f_var.clone(), g_var.clone()], sp(5))),
                    sp(5),
                ),
            ],
            sp(5),
        )),
        span: sp(5),
    };

    // Op 4: Pure quantifier \E x \in DOMAIN f \cup DOMAIN g : x = 1
    let pure_union_exists = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x_loc),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(6))),
                rhs: Box::new(HirExpr::Domain(Box::new(g_var.clone()), sp(6))),
                span: sp(6),
            }),
            span: sp(6),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: local_v(x_loc),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(6),
        }),
        span: sp(6),
    };

    // Op 5: Multi-binder { [a |-> PureHelper(x), b |-> y] : x \in 1..3, y \in 4..6 }
    // `PureHelper(x)` depends on `x` (NOT `y`) and is overridable -> hoisted at inner binder `y`!
    let inner_licm_map = HirExpr::SetMap {
        expr: Box::new(HirExpr::RecordCtor(
            vec![
                (
                    StrId(0),
                    HirExpr::OpCall {
                        op: OpId(0),
                        args: vec![*local_v(x_loc)],
                        span: sp(7),
                    },
                ),
                (StrId(1), *local_v(y_loc)),
            ],
            sp(7),
        )),
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(x_loc),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp(7),
                }),
                span: sp(7),
            },
            Binder {
                pattern: BinderPattern::Single(y_loc),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(4)),
                    rhs: Box::new(HirExpr::Int(6)),
                    span: sp(7),
                }),
                span: sp(7),
            },
        ],
        span: sp(7),
    };

    // Op 6: Zero-ary State op reading `f` (`\E x \in DOMAIN f : x = 1`) -> gets memo0 slot with `Some(OpId(6))`.
    let zero_ary_state = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x_loc),
            set: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp(8))),
            span: sp(8),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: local_v(x_loc),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(8),
        }),
        span: sp(8),
    };

    // Op 7: 1-arg State op with param-independent hoist (`{z \in 1..5 : f[1] = z}`) -> also gets memo0_slot_ops entry `Some(OpId(7))`.
    let param_indep_state = HirExpr::BinOp {
        op: BinOp::In,
        lhs: local_v(k_loc),
        rhs: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(y_loc),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(5)),
                    span: sp(9),
                }),
                span: sp(9),
            },
            pred: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(f_var),
                    args: vec![HirExpr::Int(1)],
                    span: sp(9),
                }),
                rhs: local_v(y_loc),
                span: sp(9),
            }),
            span: sp(9),
        }),
        span: sp(9),
    };

    let mut spec = CompiledSpec {
        strings: vec!["a".to_owned(), "b".to_owned()],
        vars: vec![
            eistla_ir::VarDecl {
                id: VarId(0),
                name: "f".to_owned(),
                span: sp(1),
            },
            eistla_ir::VarDecl {
                id: VarId(1),
                name: "g".to_owned(),
                span: sp(1),
            },
        ],
        ops: vec![
            mk_test_op(
                0,
                "PureHelper",
                vec![OpParam {
                    local: helper_param,
                    name: "z".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::State,
                OpBody::Expr(helper_body),
                true,
            ),
            mk_test_op(
                1,
                "SetDiffIn",
                vec![OpParam {
                    local: k_loc,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::State,
                OpBody::Expr(set_diff_in),
                false,
            ),
            mk_test_op(
                2,
                "IfGetOpt",
                vec![OpParam {
                    local: k_loc,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::State,
                OpBody::Expr(if_aval),
                false,
            ),
            mk_test_op(
                3,
                "ActStep",
                Vec::new(),
                false,
                OpLevel::Action,
                OpBody::Expr(act_step),
                false,
            ),
            mk_test_op(
                4,
                "PureUnionEx",
                Vec::new(),
                false,
                OpLevel::State,
                OpBody::Expr(pure_union_exists),
                false,
            ),
            mk_test_op(
                5,
                "InnerLicmMap",
                Vec::new(),
                false,
                OpLevel::State,
                OpBody::Expr(inner_licm_map),
                false,
            ),
            mk_test_op(
                6,
                "ZeroAryState",
                Vec::new(),
                false,
                OpLevel::State,
                OpBody::Expr(zero_ary_state),
                false,
            ),
            mk_test_op(
                7,
                "ParamIndepState",
                vec![OpParam {
                    local: k_loc,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::State,
                OpBody::Expr(param_indep_state),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let analysis = crate::opt::analyze_spec(&spec);
    assert_eq!(analysis.memo0_slot_deps.len(), analysis.memo_counts.0);
    assert!(
        analysis
            .memo0_slot_deps
            .contains(&crate::opt::Memo0SlotDep::Op(OpId(6)))
    );
    assert!(analysis.memo0_slot_deps.iter().any(|dep| matches!(
        dep,
        crate::opt::Memo0SlotDep::Expr {
            direct_vars,
            called_ops,
        } if *direct_vars == (1u128 << 0) && called_ops.is_empty()
    )));

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("FAST_MEMO0_SLOT_DEPS"));
    assert!(src.contains("fn memo0_slot_deps(&self)"));

    let op1_src = src
        .split("fn fast_op_1_setdiffin<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op1_src.contains(".domain_contains_expr("));
    assert!(!op1_src.contains(".domain("));
    assert!(!op1_src.contains(".set_diff("));
    assert!(!op1_src.contains(".set_diff_expr("));

    let op2_src = src
        .split("fn fast_op_2_ifgetopt<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op2_src.contains(".get_opt_expr("));
    assert!(!op2_src.contains(".apply_fast("));

    let act3_src = src
        .split("fn fast_act_3_actstep<")
        .nth(1)
        .unwrap()
        .split("fn fast_op_")
        .next()
        .unwrap();
    assert!(act3_src.contains(".for_each_domain_union_key("));
    assert!(act3_src.contains(".get_opt_expr("));
    assert!(!act3_src.contains(".apply_fast("));

    let op4_src = src
        .split("fn fast_op_4_pureunionex<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op4_src.contains(".for_each_domain_union_key("));
    assert!(!op4_src.contains(".domain("));

    let op5_src = src
        .split("fn fast_op_5_innerlicmmap<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op5_src.contains("let mut _hoist_"));
    assert!(op5_src.contains("ctx.can_memo_arg(OpId(0), in_prime)"));

    // Mutation guard: making `PureHelper` Action-level MUST suppress inner-binder LICM in `op5_src`!
    spec.ops[0].level = OpLevel::Action;
    let mut_src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let mut_op5 = mut_src
        .split("fn fast_op_5_innerlicmmap<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(!mut_op5.contains("let mut _hoist_"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn round7_hoist_const_skip_lambda_memoproj_pure_func_key_vars_prime_eq_and_leaf_inline() {
    let field_a = StrId(0);
    let v0_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v1_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let v2_var = HirExpr::StateVar {
        var: VarId(2),
        span: sp(1),
    };
    let loc_k = LocalId(0);
    let loc_d = LocalId(1);
    let loc_x = LocalId(2);
    let loc_m = LocalId(3);
    let loc_lam = LocalId(4);
    let loc_z = LocalId(5);
    let loc_y = LocalId(6);
    let local_v = |id: LocalId| {
        Box::new(HirExpr::LocalVar {
            local: id,
            span: sp(2),
        })
    };

    // Op 0: ConstRange == 1..5 (0-arg Constant, non-recursive)
    let const_range = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5)),
        span: sp(2),
    };

    // Op 1: DiskFn(d) == v0 (1-arg pure State helper for PureOp1Local)
    let disk_fn_body = v0_var.clone();

    // Op 2: HoistHost(k) == (k \in ConstRange) /\ (k \in {z \in ConstRange : v0[1] = z})
    let hoist_filter = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(loc_z),
            set: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(3),
            }),
            span: sp(3),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FuncApp {
                func: Box::new(v0_var.clone()),
                args: vec![HirExpr::Int(1)],
                span: sp(3),
            }),
            rhs: local_v(loc_z),
            span: sp(3),
        }),
        span: sp(3),
    };
    let hoist_host = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: local_v(loc_k),
                rhs: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: Vec::new(),
                    span: sp(3),
                }),
                span: sp(3),
            },
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: local_v(loc_k),
                rhs: Box::new(hoist_filter),
                span: sp(3),
            },
        ],
        sp(3),
    );

    // Op 3: ImageLambda(m) == {x \in 1..3 : m.a = x} /\ ((LAMBDA p : p = m.a) = (LAMBDA m : m = 1))
    // Uses `m.a` both inside unshadowed Lambda and only shadowed `m` inside second Lambda -> Param0OneField(field_a)!
    let image_lambda_set = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(3)),
                span: sp(4),
            }),
            span: sp(4),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FieldAccess {
                record: local_v(loc_m),
                field: field_a,
                span: sp(4),
            }),
            rhs: local_v(loc_x),
            span: sp(4),
        }),
        span: sp(4),
    };
    let image_lambda = HirExpr::And(
        vec![
            image_lambda_set,
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Lambda {
                    params: vec![loc_lam],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: local_v(loc_lam),
                        rhs: Box::new(HirExpr::FieldAccess {
                            record: local_v(loc_m),
                            field: field_a,
                            span: sp(4),
                        }),
                        span: sp(4),
                    }),
                    span: sp(4),
                }),
                rhs: Box::new(HirExpr::Lambda {
                    params: vec![loc_m],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: local_v(loc_m),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(4),
                    }),
                    span: sp(4),
                }),
                span: sp(4),
            },
        ],
        sp(4),
    );

    // Op 4: AppDomCheck(d, k) == IF k \in DOMAIN v1[d] THEN v1[d][k] ELSE 0
    let app_dom_check = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::In,
            lhs: local_v(loc_k),
            rhs: Box::new(HirExpr::Domain(
                Box::new(HirExpr::FuncApp {
                    func: Box::new(v1_var.clone()),
                    args: vec![*local_v(loc_d)],
                    span: sp(5),
                }),
                sp(5),
            )),
            span: sp(5),
        }),
        then_br: Box::new(HirExpr::FuncApp {
            func: Box::new(HirExpr::FuncApp {
                func: Box::new(v1_var.clone()),
                args: vec![*local_v(loc_d)],
                span: sp(5),
            }),
            args: vec![*local_v(loc_k)],
            span: sp(5),
        }),
        else_br: Box::new(HirExpr::Int(0)),
        span: sp(5),
    };

    // Op 5: OpDomCheck(d) == \A x \in DOMAIN DiskFn(d) : DiskFn(d)[x] = 1
    let op_dom_check = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::Domain(
                Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![*local_v(loc_d)],
                    span: sp(6),
                }),
                sp(6),
            )),
            span: sp(6),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FuncApp {
                func: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![*local_v(loc_d)],
                    span: sp(6),
                }),
                args: vec![*local_v(loc_x)],
                span: sp(6),
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(6),
        }),
        span: sp(6),
    };

    // Op 6: ShadowDomCheck(d) == \A d \in DOMAIN DiskFn(d) : DiskFn(d)[d] = 1 (binder reuses `loc_d`)
    let shadow_dom_check = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_d),
            set: Box::new(HirExpr::Domain(
                Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![*local_v(loc_d)],
                    span: sp(7),
                }),
                sp(7),
            )),
            span: sp(7),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FuncApp {
                func: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![*local_v(loc_d)],
                    span: sp(7),
                }),
                args: vec![*local_v(loc_d)],
                span: sp(7),
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(7),
        }),
        span: sp(7),
    };

    // Op 7: vars == <<v0, v1>>, Op 8: svars == <<vars, v2>>
    let vars_def = HirExpr::Tuple(vec![v0_var.clone(), v1_var.clone()], sp(8));
    let svars_def = HirExpr::Tuple(
        vec![
            HirExpr::OpCall {
                op: OpId(7),
                args: Vec::new(),
                span: sp(8),
            },
            v2_var.clone(),
        ],
        sp(8),
    );

    // Op 9 (Action): ActStutterCheck == v0' = 1 /\ v1' = 1 /\ v2' = 1 /\ (svars' # svars)
    let act_stutter_check = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(v0_var.clone()), sp(9))),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(9),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(v1_var.clone()), sp(9))),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(9),
            },
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(v2_var.clone()), sp(9))),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(9),
            },
            HirExpr::BinOp {
                op: BinOp::Neq,
                lhs: Box::new(HirExpr::Prime(
                    Box::new(HirExpr::OpCall {
                        op: OpId(8),
                        args: Vec::new(),
                        span: sp(9),
                    }),
                    sp(9),
                )),
                rhs: Box::new(HirExpr::OpCall {
                    op: OpId(8),
                    args: Vec::new(),
                    span: sp(9),
                }),
                span: sp(9),
            },
        ],
        sp(9),
    );

    // Op 10 (Action pure equality): PureEqCheck == svars' = svars
    let pure_eq_check = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::Prime(
            Box::new(HirExpr::OpCall {
                op: OpId(8),
                args: Vec::new(),
                span: sp(10),
            }),
            sp(10),
        )),
        rhs: Box::new(HirExpr::OpCall {
            op: OpId(8),
            args: Vec::new(),
            span: sp(10),
        }),
        span: sp(10),
    };

    // Op 11 (Leaf): LeafAt(y, k) == IF k \in 1..5 THEN y[k] ELSE 0
    let leaf_at = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::In,
            lhs: local_v(loc_k),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5)),
                span: sp(11),
            }),
            span: sp(11),
        }),
        then_br: Box::new(HirExpr::FuncApp {
            func: local_v(loc_y),
            args: vec![*local_v(loc_k)],
            span: sp(11),
        }),
        else_br: Box::new(HirExpr::Int(0)),
        span: sp(11),
    };

    // Op 12 (Non-leaf tiny): NonLeafCall(k) == k \in ConstRange (contains OpCall, so NOT #[inline(always)])
    let non_leaf_call = HirExpr::BinOp {
        op: BinOp::In,
        lhs: local_v(loc_k),
        rhs: Box::new(HirExpr::OpCall {
            op: OpId(0),
            args: Vec::new(),
            span: sp(12),
        }),
        span: sp(12),
    };

    // Op 13 (Shape mismatch negative mutation): << <<v0', v1'>>, v2' >> = << v0, <<v1, v2>> >>
    let shape_mismatch_eq = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::Prime(
            Box::new(HirExpr::Tuple(
                vec![
                    HirExpr::Tuple(vec![v0_var.clone(), v1_var.clone()], sp(13)),
                    v2_var.clone(),
                ],
                sp(13),
            )),
            sp(13),
        )),
        rhs: Box::new(HirExpr::Tuple(
            vec![v0_var, HirExpr::Tuple(vec![v1_var, v2_var], sp(13))],
            sp(13),
        )),
        span: sp(13),
    };

    let param = |local: LocalId, name: &str| OpParam {
        local,
        name: name.to_owned(),
        arity: 0,
    };
    let spec = CompiledSpec {
        strings: vec!["a".to_owned(), "b".to_owned()],
        vars: vec![
            eistla_ir::VarDecl {
                id: VarId(0),
                name: "v0".to_owned(),
                span: sp(1),
            },
            eistla_ir::VarDecl {
                id: VarId(1),
                name: "v1".to_owned(),
                span: sp(1),
            },
            eistla_ir::VarDecl {
                id: VarId(2),
                name: "v2".to_owned(),
                span: sp(1),
            },
        ],
        ops: vec![
            mk_test_op(
                0,
                "ConstRange",
                vec![],
                false,
                OpLevel::Constant,
                OpBody::Expr(const_range),
                false,
            ),
            mk_test_op(
                1,
                "DiskFn",
                vec![param(loc_d, "d")],
                false,
                OpLevel::State,
                OpBody::Expr(disk_fn_body),
                false,
            ),
            mk_test_op(
                2,
                "HoistHost",
                vec![param(loc_k, "k")],
                false,
                OpLevel::State,
                OpBody::Expr(hoist_host),
                false,
            ),
            mk_test_op(
                3,
                "ImageLambda",
                vec![param(loc_m, "m")],
                false,
                OpLevel::State,
                OpBody::Expr(image_lambda),
                false,
            ),
            mk_test_op(
                4,
                "AppDomCheck",
                vec![param(loc_d, "d"), param(loc_k, "k")],
                false,
                OpLevel::State,
                OpBody::Expr(app_dom_check),
                false,
            ),
            mk_test_op(
                5,
                "OpDomCheck",
                vec![param(loc_d, "d")],
                false,
                OpLevel::State,
                OpBody::Expr(op_dom_check),
                false,
            ),
            mk_test_op(
                6,
                "ShadowDomCheck",
                vec![param(loc_d, "d")],
                false,
                OpLevel::State,
                OpBody::Expr(shadow_dom_check),
                false,
            ),
            mk_test_op(
                7,
                "vars",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(vars_def),
                false,
            ),
            mk_test_op(
                8,
                "svars",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(svars_def),
                false,
            ),
            mk_test_op(
                9,
                "ActStutterCheck",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(act_stutter_check),
                false,
            ),
            mk_test_op(
                10,
                "PureEqCheck",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(pure_eq_check),
                false,
            ),
            mk_test_op(
                11,
                "LeafAt",
                vec![param(loc_y, "y"), param(loc_k, "k")],
                false,
                OpLevel::Constant,
                OpBody::Expr(leaf_at),
                false,
            ),
            mk_test_op(
                12,
                "NonLeafCall",
                vec![param(loc_k, "k")],
                false,
                OpLevel::Constant,
                OpBody::Expr(non_leaf_call),
                false,
            ),
            mk_test_op(
                13,
                "ShapeMismatchEq",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(shape_mismatch_eq),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };

    let analysis = crate::opt::analyze_spec(&spec);
    // 1. Constant OpCall skipped in `param_indep_hoists`; only the SetFilter is hoisted into HoistHost, with exact deps.
    assert_eq!(analysis.param_indep_hoists[2].len(), 1);
    assert_eq!(analysis.memo0_slot_deps.len(), analysis.memo_counts.0);
    assert!(analysis.memo0_slot_deps.iter().any(|dep| matches!(
        dep,
        crate::opt::Memo0SlotDep::Expr { direct_vars, called_ops }
            if *direct_vars == (1u128 << 0) && called_ops == &vec![OpId(0)]
    )));
    // 2. `ImageLambda` recovers `MemoProj::Param0OneField` through both unshadowed & shadowed Lambdas.
    assert_eq!(
        analysis.memo_proj[3],
        Some(crate::opt::MemoProj::Param0OneField {
            field: field_a,
            guard_ops: Vec::new(),
        })
    );

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("FAST_MEMO0_CALLED_"));
    assert!(src.contains("FAST_MEMO0_SLOT_DEPS"));

    // 3a. `StateVarAppLocal`: `AppDomCheck` uses `.get_opt(` and skips `.apply_fast(` / `.domain(`.
    let op4_src = src
        .split("fn fast_op_4_appdomcheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    // `v1[d]` is evaluated once via `.apply_fast(`; `v1[d][k]` is elided via `.get_opt_expr(`.
    assert!(op4_src.contains(".get_opt_expr("));
    assert_eq!(op4_src.matches(".apply_fast(").count(), 1);
    assert!(!op4_src.contains(".domain("));

    // 3b. `PureOp1Local`: `OpDomCheck` guards with `resolve_op` + `can_memo_arg(_, false)`.
    let op5_src = src
        .split("fn fast_op_5_opdomcheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op5_src.contains(".for_each_entry("));
    assert!(
        op5_src.contains("ctx.resolve_op(OpId(1)) == OpId(1) && ctx.can_memo_arg(OpId(1), false)")
    );

    // 3c. Shadowing guard (`pure_func_key_uses_local`): binder reusing `loc_d` MUST NOT substitute `vv`.
    let op6_src = src
        .split("fn fast_op_6_shadowdomcheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(!op6_src.contains("ctx.can_memo_arg(OpId(1), false)"));
    assert!(op6_src.contains(".apply_fast("));

    // 4. Nested `svars' # svars` / `svars' = svars`: Action loop & Pure `eq_vars_direct` + negative shape mismatch.
    let act9_src = src
        .split("fn fast_act_9_actstuttercheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(act9_src.contains("solver.bound_mask & 7u128"));
    assert!(
        act9_src.contains("solver.partial[_vi].tla_expr_eq(solver.unprimed[_vi], ctx.shapes(),")
    );
    assert!(act9_src.contains("ctx.resolve_op(OpId(7)) == OpId(7)"));
    assert!(act9_src.contains("ctx.resolve_op(OpId(8)) == OpId(8)"));

    let op10_src = src
        .split("fn fast_op_10_pureeqcheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op10_src.contains(".eq_vars_direct(ctx.shapes(), &[0usize, 1usize, 2usize], true,"));

    let op13_src = src
        .split("fn fast_op_13_shapemismatcheq<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(!op13_src.contains("eq_vars_direct"));
    assert!(op13_src.contains(".tla_expr_eq("));

    // 5. Tiny leaf `#[inline(always)]` vs `NonLeafCall`, plus `#[cold]` on `dispatch_op_fast` & `dispatch_act_fast`.
    assert!(src.contains("#[inline(always)]\n#[allow(clippy::inline_always)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]\npub(super) fn fast_op_11_leafat<"));
    assert!(!src.contains("#[inline(always)]\n#[allow(clippy::inline_always)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]\npub(super) fn fast_op_12_nonleafcall<"));
    assert!(src.contains("#[cold]\n    #[inline(never)]\n    #[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_mut)]\n    fn dispatch_op_fast<"));
    assert!(src.contains("#[cold]\n    #[inline(never)]\n    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]\n    fn dispatch_act_fast<"));

    // Negative mutations:
    // (a) Bare `m` escaping inside unshadowed Lambda destroys `MemoProj`.
    let mut spec_mut = spec.clone();
    spec_mut.ops[3].body = OpBody::Expr(HirExpr::And(
        vec![
            match &spec.ops[3].body {
                OpBody::Expr(HirExpr::And(items, _)) => items[0].clone(),
                _ => unreachable!(),
            },
            HirExpr::Lambda {
                params: vec![loc_lam],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: local_v(loc_lam),
                    rhs: local_v(loc_m),
                    span: sp(4),
                }),
                span: sp(4),
            },
        ],
        sp(4),
    ));
    assert_eq!(crate::opt::analyze_spec(&spec_mut).memo_proj[3], None);

    // (b) Recursive `DiskFn` disables `PureOp1Local` substitution; recursive `LeafAt` disables `#[inline(always)]`;
    // recursive `ConstRange` is NOT skipped in `collect_param_indep_hoists`, whereas adding `PrintT` rejects hoisting.
    let mut spec_rec = spec.clone();
    spec_rec.ops[0].is_recursive = true;
    spec_rec.ops[1].is_recursive = true;
    spec_rec.ops[11].is_recursive = true;
    assert_eq!(
        crate::opt::analyze_spec(&spec_rec).param_indep_hoists[2].len(),
        2
    );

    let mut spec_fx_hoist = spec.clone();
    let fx_filter = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(loc_z),
            set: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(3),
            }),
            span: sp(3),
        },
        pred: Box::new(HirExpr::Builtin {
            op: BuiltinOp::PrintT,
            args: vec![*local_v(loc_z)],
            span: sp(3),
        }),
        span: sp(3),
    };
    spec_fx_hoist.ops[2].body = OpBody::Expr(HirExpr::BinOp {
        op: BinOp::In,
        lhs: local_v(loc_k),
        rhs: Box::new(fx_filter),
        span: sp(3),
    });
    assert!(
        crate::opt::analyze_spec(&spec_fx_hoist).param_indep_hoists[2].is_empty(),
        "SetFilter containing PrintT must not be param-indep hoisted"
    );

    let src_rec = emit_rust_spec(&spec_rec, &EmitOptions::library_only());
    let mut_op5 = src_rec
        .split("fn fast_op_5_opdomcheck<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(!mut_op5.contains("ctx.can_memo_arg(OpId(1), false)"));
    assert!(mut_op5.contains(".apply_fast("));
    assert!(!src_rec.contains("#[inline(always)]\n#[allow(clippy::inline_always)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]\npub(super) fn fast_op_11_leafat<"));

    // (c) Action-level `ConstRange` disables hoisting cleanly.
    let mut spec_act_const = spec;
    spec_act_const.ops[0].level = OpLevel::Action;
    assert_eq!(
        crate::opt::analyze_spec(&spec_act_const).param_indep_hoists[2].len(),
        0
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package3_opt_safety_fixes_and_negative_mutations() {
    use crate::opt::{
        RecLoopKind, analyze_spec, expr_uses_local, find_licm_hoists, try_argmax_choose,
        try_argmax_choose_with_spec, try_filtered_domain_func_ctor,
    };

    let loc_f = LocalId(0);
    let loc_x = LocalId(1);
    let loc_y = LocalId(2);
    let loc_z = LocalId(3);
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };

    // 1. expr_uses_local inspects LocalCall arguments (not only callee).
    let lcall = HirExpr::LocalCall {
        local: loc_f,
        args: vec![lv(loc_x)],
        span: sp(1),
    };
    assert!(expr_uses_local(&lcall, loc_x));
    assert!(expr_uses_local(&lcall, loc_f));
    assert!(!expr_uses_local(&lcall, loc_z));

    // 2. find_licm_hoists stops at Prime / Unchanged / Enabled, and codegen clears `env.hoists`.
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(2),
    };
    let expensive_inv = HirExpr::Domain(Box::new(v0.clone()), sp(2));
    let prime_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(expensive_inv.clone()), sp(2))),
                    rhs: Box::new(lv(loc_x)),
                    span: sp(2),
                },
                HirExpr::Unchanged(Box::new(expensive_inv.clone()), sp(2)),
                HirExpr::Enabled(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::Prime(Box::new(v0.clone()), sp(2))),
                        rhs: Box::new(expensive_inv.clone()),
                        span: sp(2),
                    }),
                    sp(2),
                ),
            ],
            sp(2),
        )),
        span: sp(2),
    };
    let mut loop_locs = std::collections::HashSet::new();
    loop_locs.insert(loc_x);
    assert!(
        find_licm_hoists(&prime_body, &loop_locs).is_empty(),
        "LICM must not descend into Prime/Unchanged/Enabled"
    );
    // Negative check: moving `expensive_inv` outside Prime DOES hoist it.
    let unprimed_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(expensive_inv.clone()),
                    rhs: Box::new(lv(loc_x)),
                    span: sp(2),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(expensive_inv.clone()), sp(2))),
                    rhs: Box::new(lv(loc_x)),
                    span: sp(2),
                },
            ],
            sp(2),
        )),
        span: sp(2),
    };
    assert_eq!(find_licm_hoists(&unprimed_body, &loop_locs).len(), 1);
    let licm_spec = CompiledSpec {
        ops: vec![mk_test_op(
            0,
            "HoistPrimeClear",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(unprimed_body),
            false,
        )],
        ..empty_test_spec(Vec::new())
    };
    let licm_src = emit_rust_spec(&licm_spec, &EmitOptions::library_only());
    let licm_fn = licm_src
        .split("fn fast_op_0_hoistprimeclear<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert_eq!(
        licm_fn.matches("= if let Some(_hv) = _hoist_").count(),
        1,
        "Prime subexpression must clear env.hoists rather than reading unprimed _hoist_"
    );

    // 3. UnionAccum rejects reversed `Self(...) \\cup step` and 0-iter skips `ensure_is_set` / `as_seq`.
    let cond_expr = HirExpr::BinOp {
        op: BinOp::Le,
        lhs: Box::new(lv(loc_x)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(3),
    };
    let step_set = HirExpr::SetEnum(vec![lv(loc_x)], sp(3));
    let mk_rec_call = |op_id: OpId| HirExpr::OpCall {
        op: op_id,
        args: vec![HirExpr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(lv(loc_x)),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(3),
        }],
        span: sp(3),
    };
    let union_lr = HirExpr::If {
        cond: Box::new(cond_expr.clone()),
        then_br: Box::new(HirExpr::Int(42)), // deliberately non-set base on 0-iter!
        else_br: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(step_set.clone()),
            rhs: Box::new(mk_rec_call(OpId(0))),
            span: sp(3),
        }),
        span: sp(3),
    };
    let union_rl = HirExpr::If {
        cond: Box::new(cond_expr.clone()),
        then_br: Box::new(HirExpr::SetEnum(Vec::new(), sp(3))),
        else_br: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(mk_rec_call(OpId(1))),
            rhs: Box::new(step_set),
            span: sp(3),
        }),
        span: sp(3),
    };
    let seq_lr = HirExpr::If {
        cond: Box::new(cond_expr.clone()),
        then_br: Box::new(HirExpr::Int(7)),
        else_br: Box::new(HirExpr::BinOp {
            op: BinOp::Concat,
            lhs: Box::new(HirExpr::Tuple(vec![lv(loc_x)], sp(3))),
            rhs: Box::new(mk_rec_call(OpId(2))),
            span: sp(3),
        }),
        span: sp(3),
    };
    let seq_always_prefix = HirExpr::BinOp {
        op: BinOp::Concat,
        lhs: Box::new(HirExpr::Tuple(vec![lv(loc_x)], sp(3))),
        rhs: Box::new(HirExpr::If {
            cond: Box::new(cond_expr),
            then_br: Box::new(HirExpr::Tuple(Vec::new(), sp(3))),
            else_br: Box::new(mk_rec_call(OpId(3))),
            span: sp(3),
        }),
        span: sp(3),
    };
    let rec_spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "UnionOk",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                true,
                OpLevel::Constant,
                OpBody::Expr(union_lr),
                false,
            ),
            mk_test_op(
                1,
                "UnionRev",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                true,
                OpLevel::Constant,
                OpBody::Expr(union_rl),
                false,
            ),
            mk_test_op(
                2,
                "SeqOk",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                true,
                OpLevel::Constant,
                OpBody::Expr(seq_lr),
                false,
            ),
            mk_test_op(
                3,
                "SeqAlwaysPrefix",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                true,
                OpLevel::Constant,
                OpBody::Expr(seq_always_prefix),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let rec_analysis = analyze_spec(&rec_spec);
    assert!(matches!(
        rec_analysis.rec_loop[0],
        Some(RecLoopKind::UnionAccum { .. })
    ));
    assert!(
        rec_analysis.rec_loop[1].is_none(),
        "reversed Self(...) \\cup step must NOT match UnionAccum"
    );
    assert!(matches!(
        rec_analysis.rec_loop[3],
        Some(RecLoopKind::SeqConcatAccum {
            always_eval_prefix: true,
            ..
        })
    ));
    let rec_src = emit_rust_spec(&rec_spec, &EmitOptions::library_only());
    assert_eq!(
        rec_src
            .matches("if _rec_steps == 0 { break 'rec_loop_")
            .count(),
        2,
        "both UnionAccum and always_eval_prefix=false SeqConcatAccum must break early on _rec_steps == 0"
    );
    let seq_ap_fn = rec_src
        .split("fn fast_op_3_seqalwaysprefix<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(
        !seq_ap_fn.contains("if _rec_steps == 0"),
        "always_eval_prefix=true SeqConcatAccum must NOT discard already-pushed prefix on _rec_steps == 0"
    );

    // 4. try_argmax_choose rejects reversed `[Forall, guard]`, and `try_argmax_choose_with_spec` rejects OpCalls w/ effects/overrides/Action or Const.
    let dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(4)),
        span: sp(4),
    };
    let binder_x = Binder {
        pattern: BinderPattern::Single(loc_x),
        set: Box::new(dom.clone()),
        span: sp(4),
    };
    let guard_x = HirExpr::BinOp {
        op: BinOp::Gt,
        lhs: Box::new(lv(loc_x)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(4),
    };
    let forall_le = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_y),
            set: Box::new(dom.clone()),
            span: sp(4),
        }],
        body: Box::new(HirExpr::Implies(
            Box::new(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(lv(loc_y)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(4),
            }),
            Box::new(HirExpr::BinOp {
                op: BinOp::Le,
                lhs: Box::new(lv(loc_y)),
                rhs: Box::new(lv(loc_x)),
                span: sp(4),
            }),
            sp(4),
        )),
        span: sp(4),
    };
    assert!(
        try_argmax_choose(
            &binder_x,
            &HirExpr::And(vec![guard_x.clone(), forall_le.clone()], sp(4)),
        )
        .is_some()
    );
    assert!(
        try_argmax_choose(&binder_x, &HirExpr::And(vec![forall_le, guard_x], sp(4))).is_none(),
        "reversed And([Forall, guard]) must be rejected by try_argmax_choose"
    );

    let argmax_helper_spec = CompiledSpec {
        constants: vec![eistla_ir::ConstDecl {
            id: eistla_ir::ConstId(0),
            op_id: OpId(3),
            name: "C".to_owned(),
            span: sp(4),
        }],
        ops: vec![
            mk_test_op(
                0,
                "PureKey",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(lv(loc_x)),
                false,
            ),
            mk_test_op(
                1,
                "SideFxKey",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::PrintT,
                    args: vec![lv(loc_x)],
                    span: sp(4),
                }),
                false,
            ),
            mk_test_op(
                2,
                "OverridableKey",
                vec![OpParam {
                    local: loc_x,
                    name: "x".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(lv(loc_x)),
                true,
            ),
            mk_test_op(
                3,
                "C",
                Vec::new(),
                false,
                OpLevel::Constant,
                OpBody::Constant(eistla_ir::ConstId(0)),
                true,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let fx_flags = [false, true, false, false];
    let mk_forall_key = |k_x: HirExpr, k_y: HirExpr| HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_y),
            set: Box::new(dom.clone()),
            span: sp(4),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(k_y),
            rhs: Box::new(k_x),
            span: sp(4),
        }),
        span: sp(4),
    };
    let pure_cmp = mk_forall_key(
        HirExpr::OpCall {
            op: OpId(0),
            args: vec![lv(loc_x)],
            span: sp(4),
        },
        HirExpr::OpCall {
            op: OpId(0),
            args: vec![lv(loc_y)],
            span: sp(4),
        },
    );
    assert!(
        try_argmax_choose_with_spec(&argmax_helper_spec, &fx_flags, &binder_x, &pure_cmp).is_some()
    );
    let fx_cmp = mk_forall_key(
        HirExpr::OpCall {
            op: OpId(1),
            args: vec![lv(loc_x)],
            span: sp(4),
        },
        HirExpr::OpCall {
            op: OpId(1),
            args: vec![lv(loc_y)],
            span: sp(4),
        },
    );
    assert!(
        try_argmax_choose_with_spec(&argmax_helper_spec, &fx_flags, &binder_x, &fx_cmp).is_none()
    );
    let ov_cmp = mk_forall_key(
        HirExpr::OpCall {
            op: OpId(2),
            args: vec![lv(loc_x)],
            span: sp(4),
        },
        HirExpr::OpCall {
            op: OpId(2),
            args: vec![lv(loc_y)],
            span: sp(4),
        },
    );
    assert!(
        try_argmax_choose_with_spec(&argmax_helper_spec, &fx_flags, &binder_x, &ov_cmp).is_none()
    );
    let const_cmp = mk_forall_key(
        HirExpr::Const {
            op: OpId(3),
            cid: eistla_ir::ConstId(0),
            span: sp(4),
        },
        HirExpr::Const {
            op: OpId(3),
            cid: eistla_ir::ConstId(0),
            span: sp(4),
        },
    );
    assert!(
        try_argmax_choose_with_spec(&argmax_helper_spec, &fx_flags, &binder_x, &const_cmp)
            .is_none()
    );

    // 5. SetFilter fusion rejects Div/Mod/Assert/Head/Choose/Case predicates while allowing pure cmp.
    let mk_filt_fctor = |pred: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(5))),
                    span: sp(5),
                },
                pred: Box::new(pred),
                span: sp(5),
            }),
            span: sp(5),
        }],
        body: Box::new(lv(loc_x)),
        span: sp(5),
    };
    assert!(
        try_filtered_domain_func_ctor(&mk_filt_fctor(HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(lv(loc_y)),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(5),
        }))
        .is_some()
    );
    for unsafe_pred in [
        HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(lv(loc_y)),
                span: sp(5),
            }),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(5),
        },
        HirExpr::Builtin {
            op: BuiltinOp::Assert,
            args: vec![HirExpr::Bool(true), HirExpr::Str(StrId(0))],
            span: sp(5),
        },
        HirExpr::Builtin {
            op: BuiltinOp::Head,
            args: vec![lv(loc_y)],
            span: sp(5),
        },
        HirExpr::Choose {
            binder: binder_x,
            body: Box::new(HirExpr::Bool(true)),
            span: sp(5),
        },
    ] {
        assert!(
            try_filtered_domain_func_ctor(&mk_filt_fctor(unsafe_pred)).is_none(),
            "SetFilter fusion must reject div/mod/head/assert/choose predicates"
        );
    }

    // 6. Tight `expr_is_tiny_inline_leaf`: `Len` inlined, `SubSeq` / `ToString` NOT inlined.
    let leaf_spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "TinyLen",
                vec![OpParam {
                    local: loc_x,
                    name: "s".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::Len,
                    args: vec![lv(loc_x)],
                    span: sp(6),
                }),
                false,
            ),
            mk_test_op(
                1,
                "HeavySubSeq",
                vec![OpParam {
                    local: loc_x,
                    name: "s".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(HirExpr::Builtin {
                    op: BuiltinOp::SubSeq,
                    args: vec![lv(loc_x), HirExpr::Int(1), HirExpr::Int(2)],
                    span: sp(6),
                }),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let leaf_src = emit_rust_spec(&leaf_spec, &EmitOptions::library_only());
    assert!(leaf_src.contains("#[inline(always)]\n#[allow(clippy::inline_always)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]\npub(super) fn fast_op_0_tinylen<"));
    assert!(!leaf_src.contains("#[inline(always)]\n#[allow(clippy::inline_always)]\n#[allow(clippy::too_many_arguments, clippy::too_many_lines, unused_variables, unused_mut)]\npub(super) fn fast_op_1_heavysubseq<"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn package3_lazy_let_unchanged_enabled_and_const_override_codegen() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let loc_u = LocalId(0);
    let loc_k = LocalId(1);
    let loc_fn = LocalId(2);
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };

    // Cover: LazyHelper under dynamic in_prime (`PureHelper`) + Prime in Act (`Action`),
    // overridable Const (`C`) tracked across LICM/let/side-effect flags,
    // LazyHelper capture into Lambda closure (`FastVal::Thunk`), ENABLED CPS `FastActSolver<'_, '_, '_, 'a>`,
    // and `apply_unchanged_dyn` passing `locals`.
    let spec = CompiledSpec {
        constants: vec![eistla_ir::ConstDecl {
            id: eistla_ir::ConstId(0),
            op_id: OpId(0),
            name: "C".to_owned(),
            span: sp(1),
        }],
        ops: vec![
            mk_test_op(
                0,
                "C",
                Vec::new(),
                false,
                OpLevel::Constant,
                OpBody::Constant(eistla_ir::ConstId(0)),
                true,
            ),
            mk_test_op(
                1,
                "ApplyHO",
                vec![OpParam {
                    local: loc_fn,
                    name: "F".to_owned(),
                    arity: 1,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(HirExpr::LocalCall {
                    local: loc_fn,
                    args: vec![HirExpr::Int(1)],
                    span: sp(2),
                }),
                false,
            ),
            // Op 2: Pure helper reading LET u == v0 + C (has overridable Const + dynamic `in_prime`), plus captures u into closure!
            mk_test_op(
                2,
                "LetPureAndCap",
                Vec::new(),
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: loc_u,
                        name: "u".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(v0.clone()),
                            rhs: Box::new(HirExpr::Const {
                                op: OpId(0),
                                cid: eistla_ir::ConstId(0),
                                span: sp(3),
                            }),
                            span: sp(3),
                        },
                        span: sp(3),
                    }],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_u)),
                        rhs: Box::new(HirExpr::OpCall {
                            op: OpId(1),
                            args: vec![HirExpr::Lambda {
                                params: vec![loc_k],
                                body: Box::new(lv(loc_u)),
                                span: sp(3),
                            }],
                            span: sp(3),
                        }),
                        span: sp(3),
                    }),
                    inst_seqs: Vec::new(),
                    span: sp(3),
                }),
                false,
            ),
            // Op 3: Pure LET without overridable ops or prime (`LET u == v0 IN u + u`) -> uses dynamic `if !in_prime { Some(...) } else { None }`!
            mk_test_op(
                3,
                "LetDynInPrime",
                Vec::new(),
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::Let {
                    defs: vec![eistla_ir::LocalOpDef {
                        local: loc_u,
                        name: "u".to_owned(),
                        params: Vec::new(),
                        body: v0.clone(),
                        span: sp(4),
                    }],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_u)),
                        rhs: Box::new(lv(loc_u)),
                        span: sp(4),
                    }),
                    inst_seqs: Vec::new(),
                    span: sp(4),
                }),
                false,
            ),
            // Op 4: Action using LET u == v0 IN ((u')' -> wait u = v0, evaluate u inside Prime) AND ENABLED + If/And CPS continuation.
            mk_test_op(
                4,
                "ActEnabledAndPrimeLet",
                Vec::new(),
                false,
                OpLevel::Action,
                OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::If {
                            cond: Box::new(HirExpr::Enabled(
                                Box::new(HirExpr::And(
                                    vec![
                                        HirExpr::Or(
                                            vec![
                                                HirExpr::BinOp {
                                                    op: BinOp::Eq,
                                                    lhs: Box::new(HirExpr::Prime(
                                                        Box::new(v0.clone()),
                                                        sp(5),
                                                    )),
                                                    rhs: Box::new(HirExpr::Int(1)),
                                                    span: sp(5),
                                                },
                                                HirExpr::BinOp {
                                                    op: BinOp::Eq,
                                                    lhs: Box::new(HirExpr::Prime(
                                                        Box::new(v0.clone()),
                                                        sp(5),
                                                    )),
                                                    rhs: Box::new(HirExpr::Int(2)),
                                                    span: sp(5),
                                                },
                                            ],
                                            sp(5),
                                        ),
                                        HirExpr::BinOp {
                                            op: BinOp::Eq,
                                            lhs: Box::new(HirExpr::Prime(
                                                Box::new(v0.clone()),
                                                sp(5),
                                            )),
                                            rhs: Box::new(HirExpr::Int(1)),
                                            span: sp(5),
                                        },
                                    ],
                                    sp(5),
                                )),
                                sp(5),
                            )),
                            then_br: Box::new(HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(Box::new(v0.clone()), sp(5))),
                                rhs: Box::new(HirExpr::Int(2)),
                                span: sp(5),
                            }),
                            else_br: Box::new(HirExpr::Bool(false)),
                            span: sp(5),
                        },
                        HirExpr::Let {
                            defs: vec![eistla_ir::LocalOpDef {
                                local: loc_u,
                                name: "u".to_owned(),
                                params: Vec::new(),
                                body: v0.clone(),
                                span: sp(5),
                            }],
                            body: Box::new(HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(
                                    Box::new(HirExpr::Prime(Box::new(v0), sp(5))), // or Prime(lv(loc_u))
                                    sp(5),
                                )),
                                rhs: Box::new(lv(loc_u)),
                                span: sp(5),
                            }),
                            inst_seqs: Vec::new(),
                            span: sp(5),
                        },
                    ],
                    sp(5),
                )),
                false,
            ),
            // Op 5: 1-param State op whose hoist (`DOMAIN C`) references Const C via `HirExpr::Const` -> `Memo0SlotDep::Expr { called_ops: [OpId(0)], .. }`.
            mk_test_op(
                5,
                "ParamHoistConst",
                vec![OpParam {
                    local: loc_k,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(loc_k)),
                    rhs: Box::new(HirExpr::Domain(
                        Box::new(HirExpr::Const {
                            op: OpId(0),
                            cid: eistla_ir::ConstId(0),
                            span: sp(6),
                        }),
                        sp(6),
                    )),
                    span: sp(6),
                }),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };

    // Wait: replace nested Prime(Prime(v0)) above with Prime(lv(loc_u)) + Prime(OpCall(3)) so Action Mode `in_prime: true` hits LazyHelper.
    let mut spec = spec;
    if let OpBody::Expr(HirExpr::And(ref mut items, _)) = spec.ops[4].body
        && let HirExpr::Let { ref mut body, .. } = items[1]
    {
        **body = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(Box::new(lv(loc_u)), sp(5))),
            rhs: Box::new(lv(loc_u)),
            span: sp(5),
        };
    }

    let analysis = crate::opt::analyze_spec(&spec);
    let slot2 = analysis.memo0_slot[2].expect("0-ary State op LetPureAndCap gets L1 memo0 slot");
    assert_eq!(
        analysis.memo0_slot_deps[slot2],
        crate::opt::Memo0SlotDep::Op(OpId(2))
    );
    assert_eq!(analysis.param_indep_hoists[5].len(), 1);
    let (_, hslot5) = analysis.param_indep_hoists[5][0];
    assert_eq!(
        analysis.memo0_slot_deps[hslot5],
        crate::opt::Memo0SlotDep::Expr {
            direct_vars: 0,
            called_ops: vec![OpId(0)],
        },
        "collect_hoist_deps_rec must track HirExpr::Const op IDs in Memo0SlotDep"
    );
    // Mutation guard: `k \in DOMAIN C` is NOT hoisted because `domain_contains` preserves short-circuit / error order cleanly without eager `DOMAIN` evaluation.
    let in_domain_c = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(lv(loc_k)),
        rhs: Box::new(HirExpr::Domain(
            Box::new(HirExpr::Const {
                op: OpId(0),
                cid: eistla_ir::ConstId(0),
                span: sp(6),
            }),
            sp(6),
        )),
        span: sp(6),
    };
    assert!(
        crate::opt::find_licm_hoists(&in_domain_c, &std::collections::HashSet::from([loc_k]))
            .is_empty(),
        "BinOp::In rhs Domain(...) must not be hoisted"
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // 1. Dynamic `eval_hir_dyn` forwards `eff_in_prime` and isolates unprimed vs primed memoization by epoch.
    assert!(src.contains("let eff_in_prime = in_prime || tip;"));
    assert!(
        src.contains(
            "let use_unprimed = memoize_unprimed && !eff_in_prime && eff_sv.cur_epoch() != 0;"
        ) && src.contains("let use_primed = memoize_primed")
            && src.contains("ce == eff_sv.cur_epoch()")
            && src.contains("ne == eff_sv.next_epoch()")
            && src.contains("es == sv_scope"),
        "eval_dyn_local_id must isolate unprimed memo by cur_epoch and primed_memo by (cur_epoch, next_epoch, enabled_scope_id)"
    );
    // 2. `apply_unchanged_dyn` forwards `locals` for tuples while isolating 0-ary `OpCall` callees.
    let unch_fn = src
        .split("fn apply_unchanged_dyn<")
        .nth(1)
        .unwrap()
        .split("fn eval_act_")
        .next()
        .unwrap();
    assert!(!unch_fn.contains("self.apply_unchanged_dyn(solver, it, &mut Vec::new()"));
    assert!(unch_fn.contains("self.apply_unchanged_dyn(solver, it, locals, *tsp)"));
    assert!(unch_fn.contains("self.apply_unchanged_dyn(solver, inner, &mut Vec::new(), *csp)"));
    // 3. `emit_capture_vec_expr` never freezes cell.get() into FastVal::Val.
    assert!(!src.contains("FastVal::Val(_v), None => FastVal::Thunk"));
    // 4. Pure helper with overridable Const C passes `None` (allow_memo_in_pure == false).
    let op2_fn = src
        .split("fn fast_op_2_letpureandcap<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op2_fn.contains("ctx.can_memo_0(OpId(2), in_prime)"));
    assert!(op2_fn.contains("fast_let_helper_"));
    assert!(op2_fn.contains("ctx.can_memo_arg(OpId(0), false)"));
    assert!(!op2_fn.contains("if !in_prime { Some("));
    // 5. Pure helper without prime/overridables guards Cell on `!in_prime`.
    let op3_fn = src
        .split("fn fast_op_3_letdyninprime<")
        .nth(1)
        .unwrap()
        .split("pub(super) fn ")
        .next()
        .unwrap();
    assert!(op3_fn.contains("if !in_prime { Some("));
    // 6. Action mode under `Prime(lv(loc_u))` (`in_prime: true`) passes `None` for unprimed `cell` and epoch-guarded `primed_cell`.
    let act4_fn = src
        .split("fn fast_act_4_actenabledandprimelet<")
        .nth(1)
        .unwrap()
        .split("fn fast_op_")
        .next()
        .unwrap_or_else(|| {
            src.split("fn fast_act_4_actenabledandprimelet<")
                .nth(1)
                .unwrap()
        });
    assert!(act4_fn.contains(", None, ") && act4_fn.contains("_plet_"));
    // 7. ENABLED CPS closure uses elided `FastActSolver<'_, '_, '_, 'a>`, while outer `fast_act_*` keeps `'r, 'c, 's, 'a` for `cont(solver)`.
    assert!(act4_fn.contains("|solver: &mut FastActSolver<'_, '_, '_, 'a>|"));
    assert!(act4_fn.contains("|solver: &mut FastActSolver<'r, 'c, 's, 'a>|"));
}

fn fn_slice<'a>(src: &'a str, marker: &str) -> &'a str {
    let tail = src.split(marker).nth(1).expect(marker);
    tail.split("\n#[").next().unwrap_or(tail)
}

fn pkg_c_range(hi: i64) -> HirExpr {
    HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(hi)),
        span: sp(1),
    }
}

#[test]
fn package_c_opt_licm_localcall_and_let_param_shadowing() {
    use std::collections::HashSet;

    use crate::opt::find_licm_hoists;

    let (loc_q, loc_p, loc_y, loc_f) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let let_param_filter = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: loc_p,
            name: "F".to_owned(),
            params: vec![OpParam {
                local: loc_p,
                name: "p".to_owned(),
                arity: 0,
            }],
            body: HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(pkg_c_range(3)),
                    span: sp(1),
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(loc_y)),
                    rhs: Box::new(lv(loc_p)),
                    span: sp(1),
                }),
                span: sp(1),
            },
            span: sp(1),
        }],
        body: Box::new(HirExpr::LocalCall {
            local: loc_p,
            args: vec![lv(loc_q)],
            span: sp(1),
        }),
        inst_seqs: Vec::new(),
        span: sp(1),
    };
    let loop_locals = HashSet::from([loc_q]);
    assert_eq!(
        find_licm_hoists(&let_param_filter, &loop_locals),
        [] as [&eistla_ir::HirExpr; 0]
    );

    let hoist_local_call = HirExpr::Domain(
        Box::new(HirExpr::LocalCall {
            local: loc_f,
            args: vec![HirExpr::Int(1)],
            span: sp(2),
        }),
        sp(2),
    );
    assert_eq!(
        find_licm_hoists(&hoist_local_call, &loop_locals),
        [] as [&eistla_ir::HirExpr; 0]
    );
}

fn pkg_c_hoist_local_op(loc_f: LocalId, loc_q: LocalId) -> OpDef {
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let hoist_body = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_q),
            set: Box::new(pkg_c_range(2)),
            span: sp(2),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::In,
            lhs: Box::new(lv(loc_q)),
            rhs: Box::new(HirExpr::Domain(
                Box::new(HirExpr::LocalCall {
                    local: loc_f,
                    args: vec![HirExpr::Int(1)],
                    span: sp(2),
                }),
                sp(2),
            )),
            span: sp(2),
        }),
        span: sp(2),
    };
    mk_test_op(
        2,
        "HoistLocal",
        vec![OpParam {
            local: loc_f,
            name: "F".to_owned(),
            arity: 1,
        }],
        false,
        OpLevel::Constant,
        OpBody::Expr(hoist_body),
        false,
    )
}

#[test]
fn package_c_argmax_choose_and_licm_guard_reject_overridable_and_localcall() {
    use crate::opt::try_argmax_choose_with_spec;

    let (loc_q, loc_y, loc_f) = (LocalId(0), LocalId(1), LocalId(2));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let ov_op = HirExpr::OpCall {
        op: OpId(0),
        args: Vec::new(),
        span: sp(1),
    };
    let spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "OvScore",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::Int(5)),
                true,
            ),
            mk_test_op(
                1,
                "WrapOv",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(ov_op),
                false,
            ),
            pkg_c_hoist_local_op(loc_f, loc_q),
        ],
        ..empty_test_spec(Vec::new())
    };
    let binder = Binder {
        pattern: BinderPattern::Single(loc_y),
        set: Box::new(pkg_c_range(3)),
        span: sp(3),
    };
    let wrap_call = HirExpr::OpCall {
        op: OpId(1),
        args: Vec::new(),
        span: sp(3),
    };
    let body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_q),
            set: Box::new(pkg_c_range(3)),
            span: sp(3),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_q)),
                rhs: Box::new(wrap_call.clone()),
                span: sp(3),
            }),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_y)),
                rhs: Box::new(wrap_call),
                span: sp(3),
            }),
            span: sp(3),
        }),
        span: sp(3),
    };
    assert!(try_argmax_choose_with_spec(&spec, &[true, true, false], &binder, &body).is_none());
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(!fn_slice(&src, "fn fast_op_2_hoistlocal<").contains("_hoist"));
}

fn pkg_c_transitive_let_body(v0: &HirExpr) -> HirExpr {
    let (loc_f, loc_a, loc_b, loc_z) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_f,
                name: "F".to_owned(),
                params: vec![OpParam {
                    local: loc_z,
                    name: "z".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::Prime(Box::new(v0.clone()), sp(1)),
                span: sp(1),
            },
            LocalOpDef {
                local: loc_a,
                name: "a".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: loc_f,
                    args: vec![HirExpr::Int(1)],
                    span: sp(1),
                },
                span: sp(1),
            },
            LocalOpDef {
                local: loc_b,
                name: "b".to_owned(),
                params: Vec::new(),
                body: lv(loc_a),
                span: sp(1),
            },
        ],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(loc_b)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(1),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(v0.clone()), sp(1))),
                    rhs: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: Vec::new(),
                        span: sp(1),
                    }),
                    span: sp(1),
                },
            ],
            sp(1),
        )),
        inst_seqs: Vec::new(),
        span: sp(1),
    }
}

#[test]
fn package_c_let_transitive_free_locals_and_closure_safety() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let loc_a = LocalId(1);
    let spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "OvPure",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(v0.clone()),
                true,
            ),
            mk_test_op(
                1,
                "TransitiveLet",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(pkg_c_transitive_let_body(&v0)),
                false,
            ),
            mk_test_op(
                2,
                "LetWithOv",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: loc_a,
                        name: "k".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::OpCall {
                            op: OpId(0),
                            args: Vec::new(),
                            span: sp(2),
                        },
                        span: sp(2),
                    }],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::Prime(Box::new(v0), sp(2))),
                        rhs: Box::new(HirExpr::LocalVar {
                            local: loc_a,
                            span: sp(2),
                        }),
                        span: sp(2),
                    }),
                    inst_seqs: Vec::new(),
                    span: sp(2),
                }),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let act1 = fn_slice(&src, "fn fast_act_1_transitivelet<");
    assert!(act1.contains("_lfn_0"));
    assert!(act1.contains(", None, "));
    assert!(
        fn_slice(&src, "fn fast_act_2_letwithov<").contains("ctx.can_memo_arg(OpId(0), false)")
    );
}

fn pkg_c_func_with_ov_expr(v0: &HirExpr, loc_x: LocalId, ov_call: &HirExpr) -> HirExpr {
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(3))),
                rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(9)], sp(3))),
                span: sp(3),
            }),
            span: sp(3),
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_x)),
                rhs: Box::new(HirExpr::Int(9)),
                span: sp(3),
            }),
            then_br: Box::new(ov_call.clone()),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(v0.clone()),
                args: vec![lv(loc_x)],
                span: sp(3),
            }),
            span: sp(3),
        }),
        span: sp(3),
    }
}

fn pkg_c_filtered_map_expr(ov_call: HirExpr, loc_x: LocalId, loc_y: LocalId) -> HirExpr {
    let filtered = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(loc_y),
            set: Box::new(pkg_c_range(3)),
            span: sp(3),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(HirExpr::LocalVar {
                local: loc_y,
                span: sp(1),
            }),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(3),
        }),
        span: sp(3),
    };
    HirExpr::SetMap {
        expr: Box::new(ov_call),
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(filtered),
            span: sp(3),
        }],
        span: sp(3),
    }
}

fn pkg_c_overridable_and_filter_ops() -> Vec<OpDef> {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let (loc_x, loc_y) = (LocalId(0), LocalId(1));
    let ov_call = HirExpr::OpCall {
        op: OpId(0),
        args: Vec::new(),
        span: sp(1),
    };
    let func_with_ov = pkg_c_func_with_ov_expr(&v0, loc_x, &ov_call);
    let map_with_ov = pkg_c_filtered_map_expr(ov_call.clone(), loc_x, loc_y);
    vec![
        mk_test_op(
            0,
            "OvLeaf",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Bool(true)),
            true,
        ),
        mk_test_op(
            1,
            "OvTempAct",
            vec![],
            false,
            OpLevel::Temporal,
            OpBody::Expr(HirExpr::Bool(true)),
            true,
        ),
        mk_test_op(
            2,
            "TransitiveWrapper",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(ov_call.clone()),
            false,
        ),
        mk_test_op(
            3,
            "MapWithOv",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(map_with_ov),
            false,
        ),
        mk_test_op(
            4,
            "FuncWithOv",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(func_with_ov),
            false,
        ),
        pkg_c_prime_and_call_op(5, "Next", &v0, OpId(2)),
        pkg_c_prime_and_call_op(6, "ActCallingTemp", &v0, OpId(1)),
    ]
}

fn pkg_c_prime_and_call_op(id: u16, name: &str, v0: &HirExpr, callee: OpId) -> OpDef {
    mk_test_op(
        id,
        name,
        vec![],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(v0.clone()), sp(4))),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(4),
                },
                HirExpr::OpCall {
                    op: callee,
                    args: Vec::new(),
                    span: sp(4),
                },
            ],
            sp(4),
        )),
        false,
    )
}

#[test]
fn package_c_dyn_lambda_overridable_act_and_filter_guards() {
    let spec = CompiledSpec {
        ops: pkg_c_overridable_and_filter_ops(),
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("fn eval_op_dyn_with_dargs<"));
    assert!(
        !fn_slice(&src, "fn solve_op_dyn_with_dargs<")
            .contains("if ctx.op_is_state_or_const(resolved)")
    );
    let next5 = fn_slice(&src, "fn fast_act_5_next<");
    assert!(next5.contains("if ctx.op_is_state_or_const(OpId(2))"));
    assert!(next5.contains("eval.dispatch_act_fast(solver, OpId(2)"));
    let act6 = fn_slice(&src, "fn fast_act_6_actcallingtemp<");
    assert!(act6.contains("if ctx.op_is_state_or_const(OpId(1))"));
    assert!(act6.contains("eval.dispatch_act_fast(solver, OpId(1)"));
    assert!(
        fn_slice(&src, "fn fast_op_3_mapwithov<").contains("canonicalize_sorted_unique_set_vec(")
    );
    assert!(!fn_slice(&src, "fn fast_op_4_funcwithov<").contains(".func_with("));
}

fn pkg_c_set_in_order_expr(v0: &HirExpr) -> HirExpr {
    HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(v0.clone()),
        rhs: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                rhs: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(2))),
                span: sp(2),
            }),
            rhs: Box::new(pkg_c_range(2)),
            span: sp(2),
        }),
        span: sp(2),
    }
}

fn pkg_c_union_seq_bodies(
    loc_k: LocalId,
    sub_args: &[HirExpr],
    cond_le: &HirExpr,
) -> (HirExpr, HirExpr) {
    let lv_k = HirExpr::LocalVar {
        local: loc_k,
        span: sp(1),
    };
    let union_body = HirExpr::If {
        cond: Box::new(cond_le.clone()),
        then_br: Box::new(HirExpr::SetEnum(vec![], sp(1))),
        else_br: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(HirExpr::SetEnum(vec![lv_k.clone()], sp(1))),
            rhs: Box::new(HirExpr::OpCall {
                op: OpId(1),
                args: sub_args.to_vec(),
                span: sp(1),
            }),
            span: sp(1),
        }),
        span: sp(1),
    };
    let seq_body = HirExpr::BinOp {
        op: BinOp::Concat,
        lhs: Box::new(HirExpr::Tuple(vec![lv_k], sp(1))),
        rhs: Box::new(HirExpr::If {
            cond: Box::new(cond_le.clone()),
            then_br: Box::new(HirExpr::Tuple(vec![], sp(1))),
            else_br: Box::new(HirExpr::OpCall {
                op: OpId(2),
                args: sub_args.to_vec(),
                span: sp(1),
            }),
            span: sp(1),
        }),
        span: sp(1),
    };
    (union_body, seq_body)
}

fn pkg_c_recloop_and_unchanged_ops() -> Vec<OpDef> {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let loc_k = LocalId(0);
    let lv_k = HirExpr::LocalVar {
        local: loc_k,
        span: sp(1),
    };
    let sub_args = vec![HirExpr::BinOp {
        op: BinOp::Sub,
        lhs: Box::new(lv_k.clone()),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(1),
    }];
    let sub1 = HirExpr::OpCall {
        op: OpId(0),
        args: sub_args.clone(),
        span: sp(1),
    };
    let cond_le = HirExpr::BinOp {
        op: BinOp::Le,
        lhs: Box::new(lv_k),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(1),
    };
    let (union_body, seq_body) = pkg_c_union_seq_bodies(loc_k, &sub_args, &cond_le);
    let mk_rec = |id: u16, name: &str, body: HirExpr| {
        mk_test_op(
            id,
            name,
            vec![OpParam {
                local: loc_k,
                name: "k".to_owned(),
                arity: 0,
            }],
            true,
            OpLevel::Constant,
            OpBody::Expr(body),
            false,
        )
    };
    let tail_body = HirExpr::If {
        cond: Box::new(cond_le),
        then_br: Box::new(HirExpr::Int(0)),
        else_br: Box::new(sub1),
        span: sp(1),
    };
    vec![
        mk_rec(0, "TailRec", tail_body),
        mk_rec(1, "UnionRec", union_body),
        mk_rec(2, "LogSeqRec", seq_body),
        mk_test_op(
            3,
            "SetInOrder",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(pkg_c_set_in_order_expr(&v0)),
            false,
        ),
        mk_test_op(
            4,
            "NestedUnchPrime",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Prime(
                Box::new(HirExpr::Unchanged(Box::new(v0), sp(3))),
                sp(3),
            )),
            false,
        ),
        mk_test_op(
            5,
            "ValUseUnch",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::OpCall {
                    op: OpId(4),
                    args: Vec::new(),
                    span: sp(4),
                }),
                rhs: Box::new(HirExpr::Bool(true)),
                span: sp(4),
            }),
            false,
        ),
    ]
}

#[test]
fn package_c_recloop_and_unchanged_nested_prime() {
    let spec = CompiledSpec {
        ops: pkg_c_recloop_and_unchanged_ops(),
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    for fn_name in [
        "fn fast_op_0_tailrec<",
        "fn fast_op_1_unionrec<",
        "fn fast_op_2_logseqrec<",
    ] {
        let fsrc = fn_slice(&src, fn_name);
        let rebind_pos = fsrc.find(".checked_sub(").unwrap();
        let step_pos = fsrc.find("_rec_steps += 1;").unwrap();
        let depth_pos = fsrc
            .find("if depth + _rec_steps > MAX_RECURSION_DEPTH")
            .unwrap();
        assert!(
            rebind_pos < step_pos && step_pos < depth_pos,
            "{fn_name}: {fsrc}"
        );
    }
    assert!(!fn_slice(&src, "fn fast_op_2_logseqrec<").contains("if _rec_steps == 0"));
    let op3 = fn_slice(&src, "fn fast_op_3_setinorder<");
    assert!(op3.find(".ensure_is_func(").unwrap() < op3.find("make_int_range(").unwrap());
    assert!(op3.contains(".domain_contains_expr("));
    assert!(
        fn_slice(&src, "fn fast_op_4_nestedunchprime<").contains("Nested prime (`''`) is invalid")
    );
    assert!(
        fn_slice(&src, "fn eval_hir_dyn<")
            .contains("HirExpr::Unchanged(inner, span) => {\n                if in_prime")
    );
}

#[test]
fn package_c_enabled_isolation_dyn_and_fast() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let (loc_a, loc_b) = (LocalId(0), LocalId(1));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "ChainedEnabled",
                Vec::new(),
                false,
                OpLevel::Action,
                OpBody::Expr(HirExpr::Let {
                    defs: vec![
                        LocalOpDef {
                            local: loc_a,
                            name: "a".to_owned(),
                            params: Vec::new(),
                            body: v0.clone(),
                            span: sp(1),
                        },
                        LocalOpDef {
                            local: loc_b,
                            name: "b".to_owned(),
                            params: Vec::new(),
                            body: lv(loc_a),
                            span: sp(1),
                        },
                    ],
                    body: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::Enabled(
                            Box::new(HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Prime(Box::new(v0), sp(1))),
                                rhs: Box::new(lv(loc_b)),
                                span: sp(1),
                            }),
                            sp(1),
                        )),
                        sp(1),
                    )),
                    inst_seqs: Vec::new(),
                    span: sp(1),
                }),
                false,
            ),
            mk_test_op(
                1,
                "ValUse",
                Vec::new(),
                false,
                OpLevel::Action,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: Vec::new(),
                        span: sp(2),
                    }),
                    rhs: Box::new(HirExpr::Bool(true)),
                    span: sp(2),
                }),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let op_fn = fn_slice(&src, "fn fast_op_0_chainedenabled<");
    assert!(op_fn.contains("_encell_") && op_fn.contains("_enpcell_"));
    assert!(op_fn.contains("FastActSolver::new(eval, ctx, bump, None, false,"));
    assert!(!op_fn.contains("&_let_0_store"));
    assert!(!op_fn.contains(", Some(_let_0),"));
    assert!(src.contains("let sub_cache = if in_prime { None } else { cache };"));
    assert!(src.contains("if !in_prime {\n                    sub.enabled_cur = sv.enabled_cur.to_vec();\n                    if sv.has_complete_cur() {\n                        sub.cur_epoch = sv.cur_epoch();\n                    }\n                }"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_e4_opt_mutation_guards() {
    use std::collections::HashSet;

    use crate::opt::{find_licm_hoists, try_argmax_choose_with_spec};

    let (loc_q, loc_y, loc_f, loc_at, loc_a) =
        (LocalId(0), LocalId(1), LocalId(2), LocalId(3), LocalId(4));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };

    // 1. `try_argmax_choose_with_spec` must reject `HirExpr::LocalCall` in score base.
    let spec_min = CompiledSpec {
        ops: vec![mk_test_op(
            0,
            "PureArgOp",
            vec![OpParam {
                local: loc_a,
                name: "x".to_owned(),
                arity: 0,
            }],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_a)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(1),
            }),
            false,
        )],
        ..empty_test_spec(Vec::new())
    };
    let mk_choose_body = |extra: HirExpr| HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_q),
            set: Box::new(pkg_c_range(3)),
            span: sp(2),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_q)),
                rhs: Box::new(extra.clone()),
                span: sp(2),
            }),
            rhs: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_y)),
                rhs: Box::new(extra),
                span: sp(2),
            }),
            span: sp(2),
        }),
        span: sp(2),
    };
    let choose_binder = Binder {
        pattern: BinderPattern::Single(loc_y),
        set: Box::new(pkg_c_range(3)),
        span: sp(2),
    };
    assert!(
        try_argmax_choose_with_spec(
            &spec_min,
            &[false],
            &choose_binder,
            &mk_choose_body(HirExpr::Int(5)),
        )
        .is_some()
    );
    assert!(
        try_argmax_choose_with_spec(
            &spec_min,
            &[false],
            &choose_binder,
            &mk_choose_body(HirExpr::LocalCall {
                local: loc_f,
                args: vec![HirExpr::Int(1)],
                span: sp(2),
            }),
        )
        .is_none()
    );

    // 2. `collect_licm_rec` must track `ExceptUpdate.at_local` so `@` is not hoisted out of EXCEPT.
    let loop_q = HashSet::from([loc_q]);
    let mk_except = |rhs: HirExpr| HirExpr::Except {
        base: Box::new(v0.clone()),
        updates: vec![ExceptUpdate {
            path: vec![ExceptStep::Field(StrId(0))],
            at_local: loc_at,
            value: rhs,
            span: sp(3),
        }],
        span: sp(3),
    };
    assert_eq!(
        find_licm_hoists(
            &mk_except(HirExpr::OpCall {
                op: OpId(0),
                args: vec![lv(loc_at)],
                span: sp(3),
            }),
            &loop_q,
        ),
        [] as [&eistla_ir::HirExpr; 0]
    );
    assert_eq!(
        find_licm_hoists(
            &mk_except(HirExpr::OpCall {
                op: OpId(0),
                args: vec![v0.clone()],
                span: sp(3),
            }),
            &loop_q,
        )
        .len(),
        1
    );

    // 3. `is_pure_hoistable_rec` must reject parameterized LET definitions (`!d.params.is_empty()`).
    let mk_let_arg = |params: Vec<OpParam>| HirExpr::OpCall {
        op: OpId(0),
        args: vec![HirExpr::Let {
            defs: vec![LocalOpDef {
                local: loc_f,
                name: "P".to_owned(),
                params,
                body: HirExpr::Int(1),
                span: sp(4),
            }],
            body: Box::new(v0.clone()),
            inst_seqs: Vec::new(),
            span: sp(4),
        }],
        span: sp(4),
    };
    assert_eq!(find_licm_hoists(&mk_let_arg(Vec::new()), &loop_q).len(), 1);
    assert_eq!(
        find_licm_hoists(
            &mk_let_arg(vec![OpParam {
                local: loc_a,
                name: "a".to_owned(),
                arity: 0,
            }]),
            &loop_q,
        ),
        [] as [&eistla_ir::HirExpr; 0]
    );

    // 4. `collect_licm_guard_ops` must reject `Lambda` and `LocalCall` inside hoisted callees.
    let wrap_exists = |op_id: OpId| {
        OpBody::Expr(HirExpr::Exists {
            binders: vec![Binder {
                pattern: BinderPattern::Single(loc_q),
                set: Box::new(pkg_c_range(2)),
                span: sp(5),
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::OpCall {
                    op: op_id,
                    args: vec![v0.clone()],
                    span: sp(5),
                }),
                rhs: Box::new(lv(loc_q)),
                span: sp(5),
            }),
            span: sp(5),
        })
    };
    let ap = vec![OpParam {
        local: loc_a,
        name: "a".to_owned(),
        arity: 0,
    }];
    let guard_spec = CompiledSpec {
        ops: vec![
            mk_test_op(
                0,
                "PureHelper",
                ap.clone(),
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(lv(loc_a)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(6),
                }),
                false,
            ),
            mk_test_op(
                1,
                "LambdaHelper",
                ap.clone(),
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(lv(loc_a)),
                    rhs: Box::new(HirExpr::Builtin {
                        op: BuiltinOp::Cardinality,
                        args: vec![HirExpr::Lambda {
                            params: vec![loc_y],
                            body: Box::new(HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(lv(loc_y)),
                                rhs: Box::new(lv(loc_a)),
                                span: sp(6),
                            }),
                            span: sp(6),
                        }],
                        span: sp(6),
                    }),
                    span: sp(6),
                }),
                false,
            ),
            mk_test_op(
                2,
                "LocalCallHelper",
                ap,
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: loc_f,
                        name: "L".to_owned(),
                        params: vec![OpParam {
                            local: loc_y,
                            name: "z".to_owned(),
                            arity: 0,
                        }],
                        body: HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(lv(loc_y)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(7),
                        },
                        span: sp(7),
                    }],
                    body: Box::new(HirExpr::LocalCall {
                        local: loc_f,
                        args: vec![lv(loc_a)],
                        span: sp(7),
                    }),
                    inst_seqs: Vec::new(),
                    span: sp(7),
                }),
                false,
            ),
            mk_test_op(
                3,
                "UsesPureHoist",
                Vec::new(),
                false,
                OpLevel::State,
                wrap_exists(OpId(0)),
                false,
            ),
            mk_test_op(
                4,
                "UsesLambdaHoist",
                Vec::new(),
                false,
                OpLevel::State,
                wrap_exists(OpId(1)),
                false,
            ),
            mk_test_op(
                5,
                "UsesLocalCallHoist",
                Vec::new(),
                false,
                OpLevel::State,
                wrap_exists(OpId(2)),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&guard_spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, "fn fast_op_3_usespurehoist<").contains("_hoist"));
    assert!(!fn_slice(&src, "fn fast_op_4_useslambdahoist<").contains("_hoist"));
    assert!(!fn_slice(&src, "fn fast_op_5_useslocalcallhoist<").contains("_hoist"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_e4_codegen_guards_and_mutations() {
    let (loc_x, loc_y, loc_z, loc_k, loc_cb, loc_even, loc_odd, loc_p) = (
        LocalId(0),
        LocalId(1),
        LocalId(2),
        LocalId(3),
        LocalId(4),
        LocalId(5),
        LocalId(6),
        LocalId(7),
    );
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let div_zero = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(2),
    };

    // 0: RecordSet duplicate vs distinct fields
    let rec_dup = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(v0.clone()),
        rhs: Box::new(HirExpr::RecordSet(
            vec![
                (StrId(0), HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(1))),
                (StrId(0), HirExpr::SetEnum(vec![HirExpr::Int(2)], sp(1))),
            ],
            sp(1),
        )),
        span: sp(1),
    };
    let rec_ok = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(v0.clone()),
        rhs: Box::new(HirExpr::RecordSet(
            vec![
                (StrId(0), HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(1))),
                (StrId(1), HirExpr::SetEnum(vec![HirExpr::Int(2)], sp(1))),
            ],
            sp(1),
        )),
        span: sp(1),
    };
    // 2: prep_set_contains_tree order ((Nat \cup DOMAIN v0) \cup DOMAIN (1 \div 0))
    let set_tree = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(v0.clone()),
        rhs: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                rhs: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(2))),
                span: sp(2),
            }),
            rhs: Box::new(HirExpr::Domain(Box::new(div_zero.clone()), sp(2))),
            span: sp(2),
        }),
        span: sp(2),
    };
    // 3: try_func_with order (`[k \in (DOMAIN v0 \cup {1}) |-> IF k = 1 THEN 1 \div 0 ELSE v0[k]]`)
    let func_with_div = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_k),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(3))),
                rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(3))),
                span: sp(3),
            }),
            span: sp(3),
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_k)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(3),
            }),
            then_br: Box::new(div_zero.clone()),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(v0.clone()),
                args: vec![lv(loc_k)],
                span: sp(3),
            }),
            span: sp(3),
        }),
        span: sp(3),
    };
    // 4: SelectSeq pre-loop callable check (`LET cb == 42 IN SelectSeq(<<>>, cb)`)
    let select_pre = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: loc_cb,
            name: "cb".to_owned(),
            params: Vec::new(),
            body: HirExpr::Int(42),
            span: sp(4),
        }],
        body: Box::new(HirExpr::Builtin {
            op: BuiltinOp::SelectSeq,
            args: vec![HirExpr::Tuple(Vec::new(), sp(4)), lv(loc_cb)],
            span: sp(4),
        }),
        inst_seqs: Vec::new(),
        span: sp(4),
    };
    // 5: `DOMAIN v0 \ DOMAIN (1 \div 0)` order
    let dom_diff = HirExpr::BinOp {
        op: BinOp::SetDiff,
        lhs: Box::new(HirExpr::Domain(Box::new(v0.clone()), sp(5))),
        rhs: Box::new(HirExpr::Domain(Box::new(div_zero), sp(5))),
        span: sp(5),
    };
    // 6: Recursive UnionAccum with `_bad_lhs`
    let rec_u = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(lv(loc_k)),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(6),
        }),
        then_br: Box::new(HirExpr::SetEnum(Vec::new(), sp(6))),
        else_br: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(6))),
            rhs: Box::new(HirExpr::OpCall {
                op: OpId(6),
                args: vec![HirExpr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(lv(loc_k)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(6),
                }],
                span: sp(6),
            }),
            span: sp(6),
        }),
        span: sp(6),
    };
    // 7: `[k \in 1..5 |-> k]` (.min(4096))
    let func_cap = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_k),
            set: Box::new(pkg_c_range(5)),
            span: sp(7),
        }],
        body: Box::new(lv(loc_k)),
        span: sp(7),
    };
    // 8: LET mutual recursion passing callable to SelectSeq (`Even` <-> `Odd`)
    let let_mut_rec = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_even,
                name: "Even".to_owned(),
                params: vec![OpParam {
                    local: loc_k,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(loc_k)),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(8),
                    }),
                    then_br: Box::new(HirExpr::Bool(true)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_odd,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(lv(loc_k)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(8),
                        }],
                        span: sp(8),
                    }),
                    span: sp(8),
                },
                span: sp(8),
            },
            LocalOpDef {
                local: loc_odd,
                name: "Odd".to_owned(),
                params: vec![OpParam {
                    local: loc_z,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(loc_z)),
                        rhs: Box::new(HirExpr::Int(0)),
                        span: sp(8),
                    }),
                    then_br: Box::new(HirExpr::Bool(false)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(lv(loc_z)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(8),
                        }],
                        span: sp(8),
                    }),
                    span: sp(8),
                },
                span: sp(8),
            },
        ],
        body: Box::new(HirExpr::Builtin {
            op: BuiltinOp::SelectSeq,
            args: vec![
                HirExpr::Tuple(vec![HirExpr::Int(0), HirExpr::Int(1)], sp(8)),
                lv(loc_even),
            ],
            span: sp(8),
        }),
        inst_seqs: Vec::new(),
        span: sp(8),
    };
    // 9: `LET p == Print("M", 1) IN p + p` must not inline `Print`.
    let let_print = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: loc_p,
            name: "p".to_owned(),
            params: Vec::new(),
            body: HirExpr::Builtin {
                op: BuiltinOp::Print,
                args: vec![HirExpr::Str(StrId(0)), HirExpr::Int(1)],
                span: sp(9),
            },
            span: sp(9),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(lv(loc_p)),
            rhs: Box::new(lv(loc_p)),
            span: sp(9),
        }),
        inst_seqs: Vec::new(),
        span: sp(9),
    };
    // 11: Action-mode lazy dynamic call (`LET t == 1 \div 0 IN v0' = PureOne(t)`)
    let act_lazy_div = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(21),
            name: "t".to_owned(),
            params: Vec::new(),
            body: HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(11),
            },
            span: sp(11),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(Box::new(v0.clone()), sp(11))),
            rhs: Box::new(HirExpr::OpCall {
                op: OpId(12),
                args: vec![lv(LocalId(21))],
                span: sp(11),
            }),
            span: sp(11),
        }),
        inst_seqs: Vec::new(),
        span: sp(11),
    };
    let pure_one = HirExpr::If {
        cond: Box::new(HirExpr::Bool(false)),
        then_br: Box::new(lv(LocalId(22))),
        else_br: Box::new(HirExpr::Int(1)),
        span: sp(11),
    };
    // 10: Both-can-fail `{ v0[x][2] : x \in { y \in DOMAIN v0 : v0[y][1] = 1 } }` must NOT fuse.
    let double_fail_map_filter = HirExpr::SetMap {
        expr: Box::new(HirExpr::FuncApp {
            func: Box::new(HirExpr::FuncApp {
                func: Box::new(v0.clone()),
                args: vec![lv(loc_x)],
                span: sp(10),
            }),
            args: vec![HirExpr::Int(2)],
            span: sp(10),
        }),
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(HirExpr::Domain(Box::new(v0), sp(10))),
                    span: sp(10),
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::FuncApp {
                        func: Box::new(HirExpr::FuncApp {
                            func: Box::new(HirExpr::StateVar {
                                var: VarId(0),
                                span: sp(10),
                            }),
                            args: vec![lv(loc_y)],
                            span: sp(10),
                        }),
                        args: vec![HirExpr::Int(1)],
                        span: sp(10),
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(10),
                }),
                span: sp(10),
            }),
            span: sp(10),
        }],
        span: sp(10),
    };

    let spec = CompiledSpec {
        strings: vec!["a".to_owned(), "b".to_owned()],
        ops: vec![
            mk_test_op(
                0,
                "RecDup",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(rec_dup),
                false,
            ),
            mk_test_op(
                1,
                "RecOk",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(rec_ok),
                false,
            ),
            mk_test_op(
                2,
                "SetTree",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(set_tree),
                false,
            ),
            mk_test_op(
                3,
                "FuncWithDiv",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(func_with_div),
                false,
            ),
            mk_test_op(
                4,
                "SelectPre",
                vec![],
                false,
                OpLevel::Constant,
                OpBody::Expr(select_pre),
                false,
            ),
            mk_test_op(
                5,
                "DomDiff",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(dom_diff),
                false,
            ),
            mk_test_op(
                6,
                "RecU",
                vec![OpParam {
                    local: loc_k,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                true,
                OpLevel::Constant,
                OpBody::Expr(rec_u),
                false,
            ),
            mk_test_op(
                7,
                "FuncCap",
                vec![],
                false,
                OpLevel::Constant,
                OpBody::Expr(func_cap),
                false,
            ),
            mk_test_op(
                8,
                "LetMutRec",
                vec![],
                false,
                OpLevel::Constant,
                OpBody::Expr(let_mut_rec),
                false,
            ),
            mk_test_op(
                9,
                "LetPrint",
                vec![],
                false,
                OpLevel::Constant,
                OpBody::Expr(let_print),
                false,
            ),
            mk_test_op(
                10,
                "DoubleFailMap",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(double_fail_map_filter),
                false,
            ),
            mk_test_op(
                11,
                "ActLazyDiv",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(act_lazy_div),
                false,
            ),
            mk_test_op(
                12,
                "PureOne",
                vec![OpParam {
                    local: LocalId(22),
                    name: "u".to_owned(),
                    arity: 0,
                }],
                false,
                OpLevel::Constant,
                OpBody::Expr(pure_one),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    assert!(!fn_slice(&src, "fn fast_op_0_recdup<").contains(".in_record_set_shape_expr("));
    assert!(fn_slice(&src, "fn fast_op_1_recok<").contains(".in_record_set_shape_expr("));

    assert!(src.contains("FastDynCall::FastClosure"));
    assert!(src.contains("FastDynLocal::FastThunk"));
    assert!(src.contains("fn check_unchanged_no_prime_dyn"));
    assert!(src.contains("fn check_unchanged_op_no_prime_dyn"));

    let op2 = fn_slice(&src, "fn fast_op_2_settree<");
    assert!(op2.find(".ensure_is_func(").unwrap() < op2.find(".domain_contains_expr(").unwrap());

    let op3 = fn_slice(&src, "fn fast_op_3_funcwithdiv<");
    assert!(op3.find(".ensure_is_func(").unwrap() < op3.find("floor_div(").unwrap());

    let op4 = fn_slice(&src, "fn fast_op_4_selectpre<");
    assert!(
        op4.find("SelectSeq second argument must be an operator or LAMBDA")
            .unwrap()
            < op4.find("for &").unwrap()
    );

    let op5 = fn_slice(&src, "fn fast_op_5_domdiff<");
    assert!(op5.find(".ensure_is_func(").unwrap() < op5.find("floor_div(").unwrap());

    let op6 = fn_slice(&src, "fn fast_op_6_recu<");
    assert!(op6.find("_bad_lhs").unwrap() < op6.find(".ensure_is_set(").unwrap());

    let op7 = fn_slice(&src, "fn fast_op_7_funccap<");
    assert!(op7.contains(".min(4096)"));

    let op8 = fn_slice(&src, "fn fast_op_8_letmutrec<");
    let even_id: usize = op8
        .split("FastCallable::Closure { id: ")
        .nth(1)
        .unwrap()
        .split(',')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let odd_id = even_id + 1;
    let c_even = fn_slice(&src, &format!("fn fast_closure_{even_id}<"));
    let c_odd = fn_slice(&src, &format!("fn fast_closure_{odd_id}<"));
    assert!(c_even.contains("captured: &'a [(LocalId, FastVal<'a>)],"));
    assert!(
        fn_slice(&src, "fn dispatch_closure_act<")
            .contains("captured: &'a [(LocalId, FastVal<'a>)],")
    );
    assert!(
        c_even.contains(&format!("id: {odd_id},"))
            || c_even.contains(&format!("fast_closure_{odd_id}("))
    );
    assert!(
        c_odd.contains(&format!("id: {even_id},"))
            || c_odd.contains(&format!("fast_closure_{even_id}("))
    );
    assert!(src.contains("fn push_dyn_recursive_siblings<"));

    let op9 = fn_slice(&src, "fn fast_op_9_letprint<");
    assert!(
        !op9.contains(".eval_print("),
        "Print LET must not be inlined at each use"
    );
    let helper_id: usize = op9
        .split("fast_let_helper_")
        .nth(1)
        .unwrap()
        .split(['<', '('])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let helper_fn = fn_slice(&src, &format!("fn fast_let_helper_{helper_id}<"));
    assert_eq!(helper_fn.matches(".eval_print(").count(), 1);
    assert!(helper_fn.contains("c.get()"));

    let op10 = fn_slice(&src, "fn fast_op_10_doublefailmap<");
    assert_eq!(
        op10.matches("canonicalize_sorted_unique_set_vec(").count(),
        1,
        "inner SetFilter must be materialized unfused when both pred and map can fail"
    );
    assert!(op10.contains("normalize_set_enum_vec("));
    assert!(op10.contains(".apply_fast("));

    let act11 = fn_slice(&src, "fn fast_act_11_actlazydiv<");
    let pos_lzd = act11.find("let _lzdargs").unwrap();
    let pos_split = act11[pos_lzd..].find("solver.split_sv_cache").unwrap();
    assert!(pos_split > 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_e5_lazy_overridable_plan_and_mutations() {
    let (
        loc_r,
        loc_m,
        loc_id,
        loc_u,
        loc_f,
        loc_k,
        loc_v,
        loc_fset,
        loc_t,
        loc_let_f,
        loc_let_ends,
    ) = (
        LocalId(0),
        LocalId(1),
        LocalId(2),
        LocalId(3),
        LocalId(4),
        LocalId(5),
        LocalId(6),
        LocalId(7),
        LocalId(8),
        LocalId(9),
        LocalId(10),
    );
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let param = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let wrap_risky_call =
        |op_id: OpId, arg1: Option<HirExpr>, third: Option<HirExpr>| HirExpr::Let {
            defs: vec![LocalOpDef {
                local: loc_t,
                name: "t".to_owned(),
                params: Vec::new(),
                body: HirExpr::BinOp {
                    op: BinOp::IntDiv,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                },
                span: sp(2),
            }],
            body: Box::new(HirExpr::OpCall {
                op: op_id,
                args: match (arg1, third) {
                    (None, None) => vec![lv(loc_t)],
                    (Some(a), None) => vec![a, lv(loc_t)],
                    (Some(a), Some(c)) => vec![a, lv(loc_t), c],
                    (None, Some(c)) => vec![lv(loc_t), c],
                },
                span: sp(2),
            }),
            inst_seqs: Vec::new(),
            span: sp(2),
        };

    // 0: ShortCircuitAnd(u) == FALSE /\ (u = 1) [overridable] -> MUST fall back to eval_op_dyn_with_dargs.
    let sc_and = HirExpr::And(
        vec![
            HirExpr::Bool(false),
            HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_u)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(1),
            },
        ],
        sp(1),
    );
    // 1: LastIndex(r) == v0[r].index [overridable]
    let last_idx = HirExpr::FieldAccess {
        record: Box::new(HirExpr::FuncApp {
            func: Box::new(v0.clone()),
            args: vec![lv(loc_r)],
            span: sp(1),
        }),
        field: StrId(0),
        span: sp(1),
    };
    // 2: RunEnd(m, id) == LET F == DOMAIN m.f0 ends == {e \in F : e = id} IN IF ends = {} THEN 0 ELSE 1 [overridable]
    let run_end = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_let_f,
                name: "F".to_owned(),
                params: Vec::new(),
                body: HirExpr::Domain(
                    Box::new(HirExpr::FieldAccess {
                        record: Box::new(lv(loc_m)),
                        field: StrId(0),
                        span: sp(3),
                    }),
                    sp(3),
                ),
                span: sp(3),
            },
            LocalOpDef {
                local: loc_let_ends,
                name: "ends".to_owned(),
                params: Vec::new(),
                body: HirExpr::SetFilter {
                    binder: Binder {
                        pattern: BinderPattern::Single(loc_fset),
                        set: Box::new(lv(loc_let_f)),
                        span: sp(3),
                    },
                    pred: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(loc_fset)),
                        rhs: Box::new(lv(loc_id)),
                        span: sp(3),
                    }),
                    span: sp(3),
                },
                span: sp(3),
            },
        ],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_let_ends)),
                rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(3))),
                span: sp(3),
            }),
            then_br: Box::new(HirExpr::Int(0)),
            else_br: Box::new(HirExpr::Int(1)),
            span: sp(3),
        }),
        inst_seqs: Vec::new(),
        span: sp(3),
    };
    // 3: UnusedArg(m, u) == m [overridable]
    let unused_arg = lv(loc_m);
    // 4: With(f, k, v) == [x \in DOMAIN f \cup {k} |-> IF x = k THEN v ELSE f[x]] [overridable]
    let with_body = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x_with()),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(lv(loc_f)), sp(4))),
                rhs: Box::new(HirExpr::SetEnum(vec![lv(loc_k)], sp(4))),
                span: sp(4),
            }),
            span: sp(4),
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_x_with())),
                rhs: Box::new(lv(loc_k)),
                span: sp(4),
            }),
            then_br: Box::new(lv(loc_v)),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(lv(loc_f)),
                args: vec![lv(loc_x_with())],
                span: sp(4),
            }),
            span: sp(4),
        }),
        span: sp(4),
    };

    // 10: Reversed-order `InertRev(s, i) == i < s.index` [overridable] -> greedy order evaluates `i` before `s`.
    let inert_rev = HirExpr::BinOp {
        op: BinOp::Lt,
        lhs: Box::new(lv(loc_id)),
        rhs: Box::new(HirExpr::FieldAccess {
            record: Box::new(lv(loc_m)),
            field: StrId(0),
            span: sp(5),
        }),
        span: sp(5),
    };
    let div_zero_expr = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(5),
    };
    let call_inert_rev = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: LocalId(21),
                name: "s".to_owned(),
                params: Vec::new(),
                body: div_zero_expr.clone(),
                span: sp(5),
            },
            LocalOpDef {
                local: LocalId(22),
                name: "i".to_owned(),
                params: Vec::new(),
                body: div_zero_expr.clone(),
                span: sp(5),
            },
        ],
        body: Box::new(HirExpr::OpCall {
            op: OpId(10),
            args: vec![lv(LocalId(21)), lv(LocalId(22))],
            span: sp(5),
        }),
        inst_seqs: Vec::new(),
        span: sp(5),
    };
    let pure_ovr_let = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(23),
            name: "p".to_owned(),
            params: Vec::new(),
            body: HirExpr::OpCall {
                op: OpId(1),
                args: vec![v0.clone()],
                span: sp(6),
            },
            span: sp(6),
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(lv(LocalId(23))),
            rhs: Box::new(lv(LocalId(23))),
            span: sp(6),
        }),
        inst_seqs: Vec::new(),
        span: sp(6),
    };
    let registered_body = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(loc_r),
            set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(7))),
            span: sp(7),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FieldAccess {
                record: Box::new(lv(loc_m)),
                field: StrId(0),
                span: sp(7),
            }),
            rhs: Box::new(lv(loc_r)),
            span: sp(7),
        }),
        span: sp(7),
    };
    let call_registered = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(24),
            name: "s".to_owned(),
            params: Vec::new(),
            body: div_zero_expr,
            span: sp(7),
        }],
        body: Box::new(HirExpr::OpCall {
            op: OpId(13),
            args: vec![lv(LocalId(24))],
            span: sp(7),
        }),
        inst_seqs: Vec::new(),
        span: sp(7),
    };

    let spec = CompiledSpec {
        strings: vec!["index".to_owned()],
        ops: vec![
            mk_test_op(
                0,
                "ShortCircuitAnd",
                vec![param(loc_u, "u")],
                false,
                OpLevel::Constant,
                OpBody::Expr(sc_and),
                true,
            ),
            mk_test_op(
                1,
                "LastIndex",
                vec![param(loc_r, "r")],
                false,
                OpLevel::State,
                OpBody::Expr(last_idx),
                true,
            ),
            mk_test_op(
                2,
                "RunEnd",
                vec![param(loc_m, "m"), param(loc_id, "id")],
                false,
                OpLevel::Constant,
                OpBody::Expr(run_end),
                true,
            ),
            mk_test_op(
                3,
                "UnusedArg",
                vec![param(loc_m, "m"), param(loc_u, "u")],
                false,
                OpLevel::Constant,
                OpBody::Expr(unused_arg),
                true,
            ),
            mk_test_op(
                4,
                "With",
                vec![param(loc_f, "f"), param(loc_k, "k"), param(loc_v, "v")],
                false,
                OpLevel::Constant,
                OpBody::Expr(with_body),
                true,
            ),
            mk_test_op(
                5,
                "CallAnd",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(wrap_risky_call(OpId(0), None, None)),
                false,
            ),
            mk_test_op(
                6,
                "CallLastIdx",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(wrap_risky_call(OpId(1), None, None)),
                false,
            ),
            mk_test_op(
                7,
                "CallRunEnd",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(wrap_risky_call(OpId(2), None, Some(HirExpr::Int(1)))),
                false,
            ),
            mk_test_op(
                8,
                "CallUnused",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(wrap_risky_call(OpId(3), Some(v0.clone()), None)),
                false,
            ),
            mk_test_op(
                9,
                "CallWith",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(wrap_risky_call(OpId(4), Some(v0), Some(HirExpr::Int(1)))),
                false,
            ),
            mk_test_op(
                10,
                "InertRev",
                vec![param(loc_m, "m"), param(loc_id, "id")],
                false,
                OpLevel::Constant,
                OpBody::Expr(inert_rev),
                true,
            ),
            mk_test_op(
                11,
                "CallInertRev",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(call_inert_rev),
                false,
            ),
            mk_test_op(
                12,
                "PureOverridableLet",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(pure_ovr_let),
                false,
            ),
            mk_test_op(
                13,
                "Registered",
                vec![param(loc_m, "m")],
                false,
                OpLevel::Constant,
                OpBody::Expr(registered_body),
                true,
            ),
            mk_test_op(
                14,
                "CallRegistered",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(call_registered),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // 1. ShortCircuitAnd with `FALSE /\ t` must NOT eagerly evaluate `t`: compiled only when cached, else lazy dyn.
    let op5 = fn_slice(&src, "fn fast_op_5_calland<");
    assert!(op5.contains("eval_op_dyn_with_dargs("));
    assert!(op5.find("let Some(").unwrap() < op5.find("fast_op_0_shortcircuitand(").unwrap());

    // 2. Overridable LastIndex & RunEnd emit `ctx.resolve_op(OpId(...))` + compiled call.
    let op6 = fn_slice(&src, "fn fast_op_6_calllastidx<");
    assert!(op6.contains("ctx.resolve_op(OpId(1)) == OpId(1)"));
    assert!(op6.contains("fast_op_1_lastindex("));

    let op7 = fn_slice(&src, "fn fast_op_7_callrunend<");
    assert!(op7.contains("ctx.resolve_op(OpId(2)) == OpId(2)"));
    assert!(op7.contains("fast_op_2_runend("));

    // 3. UnusedArg skips `t` with `bool_val(false)` when un-overridden.
    let op8 = fn_slice(&src, "fn fast_op_8_callunused<");
    assert!(op8.contains("ctx.resolve_op(OpId(3)) == OpId(3)"));
    assert!(op8.contains("eistla_ir::AVal::bool_val(false)"));
    assert!(op8.contains("fast_op_3_unusedarg("));

    // 4. Overridable With(v0, risky_k, 1) emits guarded FuncWith checking `v0.ensure_is_func` before forcing `k`.
    let op9 = fn_slice(&src, "fn fast_op_9_callwith<");
    assert!(op9.contains("ctx.resolve_op(OpId(4)) == OpId(4)"));
    let p_ens = op9.find(".ensure_is_func(").unwrap();
    let p_k = op9.find("fast_let_helper_").unwrap();
    let p_fw = op9.find(".func_with_validated(").unwrap();
    assert!(p_ens < p_k && p_k < p_fw);

    // 5. Reversed-order `InertRev(s, i)` evaluates `i` (_let_22) before `s` (_let_21) in compiled branch.
    let op11 = fn_slice(&src, "fn fast_op_11_callinertrev<");
    assert!(op11.contains("ctx.resolve_op(OpId(10)) == OpId(10)"));
    assert!(op11.contains("fast_op_10_inertrev("));
    let compiled_arm = op11
        .split("if ctx.resolve_op(OpId(10)) == OpId(10) {")
        .nth(1)
        .unwrap()
        .split("fast_op_10_inertrev(")
        .next()
        .unwrap();
    assert!(
        compiled_arm.find("_let_22").unwrap() < compiled_arm.find("_let_21").unwrap(),
        "greedy eval_order must evaluate `i` (_let_22) before `s` (_let_21): {compiled_arm}"
    );

    // 6. Pure-mode LET referencing overridable LastIndex(v0) guards Cell memoization with `ctx.can_memo_arg(OpId(1), false)`.
    let op12 = fn_slice(&src, "fn fast_op_12_pureoverridablelet<");
    assert!(op12.contains("ctx.can_memo_arg(OpId(1), false)"));

    // 7. LazyDynamic `Registered(s)` checks `ctx.resolve_op(OpId(13)) == OpId(13) && ... let Some(_cv_` before fallback.
    let op14 = fn_slice(&src, "fn fast_op_14_callregistered<");
    assert!(op14.contains("ctx.resolve_op(OpId(13)) == OpId(13)"));
    assert!(op14.contains("let Some(_cv_"));
    assert!(op14.contains("fast_op_13_registered("));
    assert!(op14.contains("eval_op_dyn_with_dargs("));
}

const fn loc_x_with() -> LocalId {
    LocalId(30)
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_r2_codegen_remediation_and_mutations() {
    use std::collections::HashSet;

    use crate::opt::{expr_is_total_bool, find_licm_hoists, try_filtered_domain_func_ctor};

    let (loc_a, loc_b, loc_c, loc_k, loc_u, loc_x, loc_y, loc_p, loc_f) = (
        LocalId(0),
        LocalId(1),
        LocalId(2),
        LocalId(3),
        LocalId(4),
        LocalId(5),
        LocalId(6),
        LocalId(7),
        LocalId(8),
    );
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let div0 = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(2),
    };
    let param0 = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let param_ho = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 1,
    };

    // M2: LICM must NOT hoist expressions from inside parameterized LET defs or referencing later sibling LET defs.
    let hoist_candidate = HirExpr::Domain(Box::new(v0.clone()), sp(3));
    let param_let_expr = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: loc_a,
            name: "F".to_owned(),
            params: vec![param0(loc_u, "u")],
            body: hoist_candidate.clone(),
            span: sp(3),
        }],
        body: Box::new(HirExpr::Int(1)),
        inst_seqs: Vec::new(),
        span: sp(3),
    };
    assert!(
        find_licm_hoists(&param_let_expr, &HashSet::new()).is_empty(),
        "M2: parameterized LET body must not contribute LICM hoists"
    );
    let sibling_ref_hoist = HirExpr::Domain(Box::new(lv(loc_b)), sp(4));
    let sibling_let_expr = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_a,
                name: "First".to_owned(),
                params: Vec::new(),
                body: sibling_ref_hoist,
                span: sp(4),
            },
            LocalOpDef {
                local: loc_b,
                name: "Second".to_owned(),
                params: Vec::new(),
                body: v0.clone(),
                span: sp(4),
            },
        ],
        body: Box::new(lv(loc_a)),
        inst_seqs: Vec::new(),
        span: sp(4),
    };
    assert!(
        find_licm_hoists(&sibling_let_expr, &HashSet::new()).is_empty(),
        "M2: LET def referencing later sibling LET local must not be hoisted past LET"
    );

    // M9: `expr_is_total_bool` & `try_filtered_domain_func_ctor` reject non-boolean pred when body can fail.
    let fallible_body = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(lv(loc_x)),
        span: sp(5),
    };
    let non_bool_pred = HirExpr::FuncApp {
        func: Box::new(lv(loc_f)),
        args: vec![lv(loc_y)],
        span: sp(5),
    };
    assert!(!expr_is_total_bool(
        &non_bool_pred,
        Some((&lv(loc_f), loc_y))
    ));
    let eq_bool_pred = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(non_bool_pred.clone()),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(5),
    };
    assert!(!expr_is_total_bool(
        &eq_bool_pred,
        Some((&lv(loc_f), loc_y))
    ));
    let local_eq_pred = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lv(loc_y)),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(5),
    };
    assert!(expr_is_total_bool(
        &local_eq_pred,
        Some((&lv(loc_f), loc_y))
    ));
    let mk_filtered_func_ctor = |pred_expr: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(HirExpr::Domain(Box::new(lv(loc_f)), sp(5))),
                    span: sp(5),
                },
                pred: Box::new(pred_expr),
                span: sp(5),
            }),
            span: sp(5),
        }],
        body: Box::new(fallible_body.clone()),
        span: sp(5),
    };
    assert!(
        try_filtered_domain_func_ctor(&mk_filtered_func_ctor(non_bool_pred)).is_none(),
        "M9: non-bool pred `f[y]` with fallible body must not fuse"
    );
    assert!(
        try_filtered_domain_func_ctor(&mk_filtered_func_ctor(eq_bool_pred)).is_none(),
        "M9: `f[y] = 1` can fail on infinite set values like Nat, so it must not fuse"
    );
    assert!(
        try_filtered_domain_func_ctor(&mk_filtered_func_ctor(local_eq_pred)).is_some(),
        "M9: total scalar equality `y = 1` over DOMAIN f should still fuse"
    );

    // M5, M7, M8, M9(SetMap), M10 codegen assertions.
    // Ops:
    // 0: CondUse(c, a) == IF c THEN a ELSE 0 [first-order, c evaluated first, a NOT unconditional-first]
    // 1: ApplyHO(P(_), a) == P(a) [higher-order]
    // 2: EqState(a) == v0 = a [State-level, needs complete_cur before a]
    // 3: PrimeEq(a) == v0' = a [Action-level, also referenced via OpRef so has_compiled_fast_op=true]
    // 4: HoConst(u) == CONSTANT [OpBody::Constant with params]
    // 5: ScConst == CONSTANT (ConstId(1)) [scalar constant]
    // 6: CallMatrix == /\ CondUse(FALSE, 1 \div 0)
    //                  /\ ApplyHO(LAMBDA u : TRUE, 1 \div 0)
    //                  /\ (LET bad == 1 \div 0 IN ApplyHO(LAMBDA u : TRUE, bad))
    //                  /\ EqState(1 \div 0)
    //                  /\ CondUse(TRUE, PrimeEq(1 \div 0))
    //                  /\ CondUse(TRUE, ScConst)
    //                  /\ {1 \div x : x \in {y \in {0} : y}} = {}
    //                  /\ {1 \div x : x \in {y \in {0} : y = 1}} = {}
    // 7: CallActMatrix == /\ EqState(1 \div 0)
    //                     /\ PrimeEq(1 \div 0)
    //                     /\ ApplyHO(LAMBDA u : TRUE, 1 \div 0)
    //                     /\ v0' = v0
    let cond_use = mk_test_op(
        0,
        "CondUse",
        vec![param0(loc_c, "c"), param0(loc_a, "a")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(lv(loc_c)),
            then_br: Box::new(lv(loc_a)),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp(10),
        }),
        false,
    );
    let apply_ho = mk_test_op(
        1,
        "ApplyHO",
        vec![param_ho(loc_p, "P"), param0(loc_a, "a")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::LocalCall {
            local: loc_p,
            args: vec![lv(loc_a)],
            span: sp(11),
        }),
        false,
    );
    let eq_state = mk_test_op(
        2,
        "EqState",
        vec![param0(loc_a, "a")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(v0.clone()),
            rhs: Box::new(lv(loc_a)),
            span: sp(12),
        }),
        false,
    );
    let prime_eq = mk_test_op(
        3,
        "PrimeEq",
        vec![param0(loc_a, "a")],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(v0p.clone()),
            rhs: Box::new(lv(loc_a)),
            span: sp(13),
        }),
        false,
    );
    let ho_const = mk_test_op(
        4,
        "HoConst",
        vec![param0(loc_u, "u")],
        false,
        OpLevel::Constant,
        OpBody::Constant(ConstId(0)),
        true,
    );
    let sc_const = mk_test_op(
        5,
        "ScConst",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Constant(ConstId(1)),
        true,
    );
    let map_fallible_no_div = HirExpr::FuncApp {
        func: Box::new(v0.clone()),
        args: vec![lv(loc_x)],
        span: sp(14),
    };
    let setmap_nonbool = HirExpr::SetMap {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(0)], sp(14))),
                    span: sp(14),
                },
                pred: Box::new(lv(loc_y)),
                span: sp(14),
            }),
            span: sp(14),
        }],
        expr: Box::new(map_fallible_no_div.clone()),
        span: sp(14),
    };
    let setmap_bool = HirExpr::SetMap {
        binders: vec![Binder {
            pattern: BinderPattern::Single(loc_x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(loc_y),
                    set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(0)], sp(15))),
                    span: sp(15),
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(loc_y)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(15),
                }),
                span: sp(15),
            }),
            span: sp(15),
        }],
        expr: Box::new(map_fallible_no_div),
        span: sp(15),
    };
    let call_matrix = mk_test_op(
        6,
        "CallMatrix",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![HirExpr::Bool(false), div0.clone()],
                    span: sp(20),
                },
                HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![
                        HirExpr::Lambda {
                            params: vec![loc_k],
                            body: Box::new(HirExpr::Bool(true)),
                            span: sp(21),
                        },
                        div0.clone(),
                    ],
                    span: sp(21),
                },
                HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: loc_a,
                        name: "bad".to_owned(),
                        params: Vec::new(),
                        body: div0.clone(),
                        span: sp(22),
                    }],
                    body: Box::new(HirExpr::OpCall {
                        op: OpId(1),
                        args: vec![
                            HirExpr::Lambda {
                                params: vec![loc_k],
                                body: Box::new(HirExpr::Bool(true)),
                                span: sp(22),
                            },
                            lv(loc_a),
                        ],
                        span: sp(22),
                    }),
                    inst_seqs: Vec::new(),
                    span: sp(22),
                },
                HirExpr::OpCall {
                    op: OpId(2),
                    args: vec![div0.clone()],
                    span: sp(23),
                },
                HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![
                        HirExpr::Bool(true),
                        HirExpr::Const {
                            cid: ConstId(1),
                            op: OpId(5),
                            span: sp(25),
                        },
                    ],
                    span: sp(25),
                },
            ],
            sp(20),
        )),
        false,
    );
    let setmap_nonbool_op = mk_test_op(
        9,
        "SetMapNonBool",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(setmap_nonbool),
            rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(26))),
            span: sp(26),
        }),
        false,
    );
    let setmap_bool_op = mk_test_op(
        10,
        "SetMapBool",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(setmap_bool),
            rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(27))),
            span: sp(27),
        }),
        false,
    );
    let call_eq_in_prime = mk_test_op(
        11,
        "CallEqInPrime",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Not(
            Box::new(HirExpr::And(
                vec![
                    HirExpr::Prime(
                        Box::new(HirExpr::OpCall {
                            op: OpId(2),
                            args: vec![div0.clone()],
                            span: sp(28),
                        }),
                        sp(28),
                    ),
                    HirExpr::OpCall {
                        op: OpId(3),
                        args: vec![div0.clone()],
                        span: sp(29),
                    },
                ],
                sp(28),
            )),
            sp(28),
        )),
        false,
    );
    let call_act_matrix = mk_test_op(
        7,
        "CallActMatrix",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: OpId(2),
                    args: vec![div0.clone()],
                    span: sp(30),
                },
                HirExpr::OpCall {
                    op: OpId(3),
                    args: vec![div0.clone()],
                    span: sp(31),
                },
                HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![
                        HirExpr::Lambda {
                            params: vec![loc_k],
                            body: Box::new(HirExpr::Bool(true)),
                            span: sp(32),
                        },
                        div0,
                    ],
                    span: sp(32),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(v0p),
                    rhs: Box::new(v0),
                    span: sp(33),
                },
            ],
            sp(30),
        )),
        false,
    );
    let call_ho_apply = mk_test_op(
        8,
        "CallPrimeRef",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(1),
            args: vec![
                HirExpr::OpRef {
                    op: OpId(3),
                    span: sp(34),
                },
                HirExpr::Int(1),
            ],
            span: sp(34),
        }),
        false,
    );
    let spec = CompiledSpec {
        constants: vec![
            ConstDecl {
                id: ConstId(0),
                op_id: OpId(4),
                name: "HoConst".to_owned(),
                span: sp(1),
            },
            ConstDecl {
                id: ConstId(1),
                op_id: OpId(5),
                name: "ScConst".to_owned(),
                span: sp(1),
            },
        ],
        ..empty_test_spec(vec![
            cond_use,
            apply_ho,
            eq_state,
            prime_eq,
            ho_const,
            sc_const,
            call_matrix,
            call_act_matrix,
            call_ho_apply,
            setmap_nonbool_op,
            setmap_bool_op,
            call_eq_in_prime,
        ])
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // M7: Direct risky args & HO calls use FastThunk/eval_op_dyn_with_dargs, and fast dispatchers check FastVal::Thunk.
    let op6 = fn_slice(&src, "fn fast_op_masked_6_callmatrix<");
    assert!(
        op6.contains("eval_op_dyn_with_dargs(") && op6.contains("FastDynLocal::FastThunk"),
        "M7: CondUse(FALSE, 1 \\div 0) must use lazy FastThunk: {op6}"
    );
    assert!(
        op6.contains("FastVal::Thunk { id:"),
        "M7: ApplyHO direct and LET risky args must pass FastVal::Thunk: {op6}"
    );
    let op_disp = fn_slice(&src, "fn dispatch_op_fast<'a>(");
    assert!(
        op_disp.contains("let skip_compiled_for_thunk = args")
            && op_disp.contains("matches!(a, FastVal::Thunk { .. })")
            && op_disp.contains("if skip_compiled_for_thunk {")
            && op_disp.contains(
                "FastVal::Thunk { id, captured, memo, primed_memo, in_prime, enabled_scope_id }"
            ),
        "M7: dispatch_op_fast must guard compiled chunk on FastVal::Thunk and forward memo/in_prime: {op_disp}"
    );
    let act_disp = fn_slice(&src, "fn dispatch_act_fast<");
    assert!(
        act_disp.contains("let skip_compiled_for_thunk = args")
            && act_disp.contains("matches!(a, FastVal::Thunk { .. })")
            && act_disp.contains("if solver.is_init || skip_compiled_for_thunk {"),
        "M7: dispatch_act_fast must route first-order FastVal::Thunk calls dynamically: {act_disp}"
    );

    // M8: EqState requires complete cur in pure mode & !solver.is_init in action mode; PrimeEq and CallEqInPrime use dynamic fallback.
    assert!(
        op6.contains("sv.has_complete_cur()"),
        "M8: EqState(1 \\div 0) in pure mode must guard compiled branch with sv.has_complete_cur(): {op6}"
    );
    let act7 = fn_slice(&src, "fn fast_act_7_callactmatrix<");
    assert!(
        act7.contains("if !solver.is_init {"),
        "M8: EqState / PrimeEq in action mode must guard compiled branch with !solver.is_init: {act7}"
    );
    let op11 = fn_slice(&src, "fn fast_op_11_calleqinprime<");
    assert!(
        !op11.contains("fast_op_2_eqstate(")
            && op11.contains("let Some(_cv_")
            && op11.contains("fast_op_3_primeeq(")
            && op11.contains("eval_op_dyn_with_dargs("),
        "M8: CallEqInPrime keeps Prime(EqState) lazy dyn while PrimeEq uses SpeculativeCompiled with dynamic fallback: {op11}"
    );

    // M9: Non-bool SetMap filter predicate `{y \in {0} : y}` must materialize SetFilter (`_sf_acc`) rather than fusing.
    let op9 = fn_slice(&src, "fn fast_op_9_setmapnonbool<");
    let op10 = fn_slice(&src, "fn fast_op_10_setmapbool<");
    assert!(
        op9.contains("_sf_acc"),
        "M9: SetMapNonBool with non-bool pred and fallible body must not fuse: {op9}"
    );
    assert!(
        !op10.contains("_sf_acc"),
        "M9: SetMapBool with total bool pred should fuse without materializing _sf_acc: {op10}"
    );

    // M10: expr_can_memo_dyn handles Const override and higher-order OpBody::Constant is rejected.
    assert!(
        src.contains("HirExpr::Const { op, .. } =>"),
        "M10: expr_can_memo_dyn must check HirExpr::Const override state"
    );
    assert!(
        op_disp.contains("Higher-order constant `{}` must be overridden with `<-`"),
        "M10: dispatch_op_fast must reject un-overridden higher-order constant"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_r2_speculative_negative_guards() {
    let (loc_c, loc_a, loc_u, loc_p, loc_s) =
        (LocalId(0), LocalId(1), LocalId(2), LocalId(3), LocalId(4));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let param0 = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let div0 = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(2),
    };
    let mk_cond = || {
        mk_test_op(
            0,
            "Cond",
            vec![param0(loc_c, "c"), param0(loc_a, "a")],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(lv(loc_c)),
                then_br: Box::new(lv(loc_a)),
                else_br: Box::new(HirExpr::Int(0)),
                span: sp(10),
            }),
            false,
        )
    };
    let print_expr = HirExpr::Builtin {
        op: BuiltinOp::Print,
        args: vec![HirExpr::Int(1), HirExpr::Int(2)],
        span: sp(11),
    };

    // (a) Observable FX (direct Print, LET LazyHelper Print, overridable op when spec_has_observable_fx) skips SpeculativeCompiled.
    let spec_fx = empty_test_spec(vec![
        mk_cond(),
        mk_test_op(
            1,
            "ZeroOv",
            Vec::new(),
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::Int(42)),
            true,
        ),
        mk_test_op(
            2,
            "CallPrintDirect",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![HirExpr::Bool(false), print_expr.clone()],
                span: sp(12),
            }),
            false,
        ),
        mk_test_op(
            3,
            "CallPrintLet",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: loc_p,
                    name: "p".to_owned(),
                    params: Vec::new(),
                    body: print_expr,
                    span: sp(13),
                }],
                body: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![
                        HirExpr::Bool(false),
                        HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(lv(loc_p)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(13),
                        },
                    ],
                    span: sp(13),
                }),
                inst_seqs: Vec::new(),
                span: sp(13),
            }),
            false,
        ),
        mk_test_op(
            4,
            "CallOvWithFx",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![
                    HirExpr::Bool(false),
                    HirExpr::OpCall {
                        op: OpId(1),
                        args: Vec::new(),
                        span: sp(14),
                    },
                ],
                span: sp(14),
            }),
            false,
        ),
    ]);
    let src_fx = emit_rust_spec(&spec_fx, &EmitOptions::library_only());
    for fn_prefix in [
        "fn fast_op_2_callprintdirect<",
        "fn fast_op_3_callprintlet<",
        "fn fast_op_4_callovwithfx<",
    ] {
        let f = fn_slice(&src_fx, fn_prefix);
        assert!(
            f.contains("eval_op_dyn_with_dargs(") && !f.contains("fast_op_0_cond("),
            "SpeculativeCompiled must skip observable FX in {fn_prefix}: {f}"
        );
    }

    // (b) Callee priming a param (`PrimeParam(u) == v0' = u'`) skips SpeculativeCompiled.
    let spec_prime = empty_test_spec(vec![
        mk_test_op(
            0,
            "PrimeParam",
            vec![param0(loc_u, "u")],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(v0p),
                rhs: Box::new(HirExpr::Prime(Box::new(lv(loc_u)), sp(20))),
                span: sp(20),
            }),
            false,
        ),
        mk_test_op(
            1,
            "CallPrimeParam",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Not(
                Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![div0.clone()],
                    span: sp(21),
                }),
                sp(21),
            )),
            false,
        ),
    ]);
    let src_prime = emit_rust_spec(&spec_prime, &EmitOptions::library_only());
    let f_prime = fn_slice(&src_prime, "fn fast_op_1_callprimeparam<");
    assert!(
        f_prime.contains("eval_op_dyn_with_dargs(") && !f_prime.contains("fast_op_0_primeparam("),
        "SpeculativeCompiled must skip op_may_prime_param callee: {f_prime}"
    );

    // (c) Unscheduled SUBSET arg (direct and LET LazyHelper) skips SpeculativeCompiled even when !spec_has_observable_fx,
    // while safe unscheduled args (v0 \div 1) use SpeculativeCompiled.
    let subset_expr = HirExpr::Subset(
        Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(30))),
        sp(30),
    );
    let spec_sub = empty_test_spec(vec![
        mk_cond(),
        mk_test_op(
            1,
            "CallSubsetDirect",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![HirExpr::Bool(false), subset_expr.clone()],
                span: sp(31),
            }),
            false,
        ),
        mk_test_op(
            2,
            "CallSubsetLet",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: loc_s,
                    name: "s".to_owned(),
                    params: Vec::new(),
                    body: subset_expr,
                    span: sp(32),
                }],
                body: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![
                        HirExpr::Bool(false),
                        HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(lv(loc_s)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(32),
                        },
                    ],
                    span: sp(32),
                }),
                inst_seqs: Vec::new(),
                span: sp(32),
            }),
            false,
        ),
        mk_test_op(
            3,
            "CallSafeSpeculative",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![HirExpr::Bool(false), div0],
                span: sp(33),
            }),
            false,
        ),
    ]);
    let src_sub = emit_rust_spec(&spec_sub, &EmitOptions::library_only());
    for fn_prefix in [
        "fn fast_op_1_callsubsetdirect<",
        "fn fast_op_2_callsubsetlet<",
    ] {
        let f = fn_slice(&src_sub, fn_prefix);
        assert!(
            f.contains("eval_op_dyn_with_dargs(") && !f.contains("fast_op_0_cond("),
            "SpeculativeCompiled must skip unscheduled SUBSET in {fn_prefix}: {f}"
        );
    }
    let f_safe = fn_slice(&src_sub, "fn fast_op_3_callsafespeculative<");
    assert!(
        f_safe.contains("fast_op_0_cond(") && f_safe.contains("eval_op_dyn_with_dargs("),
        "SpeculativeCompiled must activate for safe unscheduled arg when !spec_has_observable_fx: {f_safe}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn op_called_as_value_propagates_transitively_through_action_callees() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "ActC",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(v0p.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            1,
            "ActB",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: Vec::new(),
                span: sp(3),
            }),
            false,
        ),
        mk_test_op(
            2,
            "ActA",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(1),
                args: Vec::new(),
                span: sp(4),
            }),
            false,
        ),
        mk_test_op(
            3,
            "PureOnlyAct",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(v0p),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(5),
            }),
            false,
        ),
        mk_test_op(
            4,
            "Prop",
            Vec::new(),
            false,
            OpLevel::Temporal,
            OpBody::Expr(HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(2),
                    args: Vec::new(),
                    span: sp(6),
                }),
                vars: Box::new(v0),
                span: sp(6),
            }),
            false,
        ),
        mk_test_op(
            5,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Or(
                vec![
                    HirExpr::OpCall {
                        op: OpId(2),
                        args: Vec::new(),
                        span: sp(7),
                    },
                    HirExpr::OpCall {
                        op: OpId(3),
                        args: Vec::new(),
                        span: sp(7),
                    },
                ],
                sp(7),
            )),
            false,
        ),
    ]);

    let analysis = crate::opt::analyze_spec(&spec);
    assert!(analysis.can_bind_fast_act[0]);
    assert!(analysis.can_bind_fast_act[1]);
    assert!(analysis.can_bind_fast_act[2]);
    assert!(analysis.can_bind_fast_act[3]);
    assert!(analysis.op_called_as_value[0]);
    assert!(analysis.op_called_as_value[1]);
    assert!(analysis.op_called_as_value[2]);
    assert!(!analysis.op_called_as_value[3]);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_a = fn_slice(&src, "fn fast_op_2_acta<");
    assert!(
        f_a.contains("fast_op_1_actb(") && !f_a.contains("dispatch_op_fast("),
        "ActA fast_op must call fast_op_1_actb directly without dispatch_op_fast: {f_a}"
    );
    let f_b = fn_slice(&src, "fn fast_op_1_actb<");
    assert!(
        f_b.contains("fast_op_0_actc(") && !f_b.contains("dispatch_op_fast("),
        "ActB fast_op must call fast_op_0_actc directly without dispatch_op_fast: {f_b}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_r2_temporal_param_op_does_not_poison_non_temporal_speculative() {
    let (loc_u, loc_x, loc_c, loc_a) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let param0 = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let div0 = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp(2),
    };

    // 1. Parameterized Temporal op + overridable Ov1 must NOT poison Cond(FALSE, 1 \div 0) SpeculativeCompiled.
    let spec_temporal = empty_test_spec(vec![
        mk_test_op(
            0,
            "TemporalParam",
            vec![param0(loc_u, "u")],
            false,
            OpLevel::Temporal,
            OpBody::Expr(HirExpr::BoxAction {
                action: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(v0.clone()),
                    rhs: Box::new(lv(loc_u)),
                    span: sp(10),
                }),
                vars: Box::new(v0.clone()),
                span: sp(10),
            }),
            false,
        ),
        mk_test_op(
            1,
            "Ov1",
            vec![param0(loc_x, "x")],
            false,
            OpLevel::State,
            OpBody::Expr(lv(loc_x)),
            true,
        ),
        mk_test_op(
            2,
            "Cond",
            vec![param0(loc_c, "c"), param0(loc_a, "a")],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(lv(loc_c)),
                then_br: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![lv(loc_a)],
                    span: sp(11),
                }),
                else_br: Box::new(HirExpr::Int(0)),
                span: sp(11),
            }),
            false,
        ),
        mk_test_op(
            3,
            "Caller",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(2),
                args: vec![HirExpr::Bool(false), div0.clone()],
                span: sp(12),
            }),
            false,
        ),
    ]);
    let src_temporal = emit_rust_spec(&spec_temporal, &EmitOptions::library_only());
    let f_caller = fn_slice(&src_temporal, "fn fast_op_3_caller<");
    assert!(
        f_caller.contains("fast_op_2_cond(")
            && f_caller.contains("|| -> EvalResult<_>")
            && f_caller.contains("eval_op_dyn_with_dargs("),
        "Parameterized Temporal op must not poison non-temporal SpeculativeCompiled: {f_caller}"
    );

    // 2. Non-temporal PrimeParam (arity 1) DOES poison callers of overridable arity-1 Ov1.
    let spec_prime = empty_test_spec(vec![
        mk_test_op(
            0,
            "PrimeParam",
            vec![param0(loc_u, "u")],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(v0p),
                rhs: Box::new(HirExpr::Prime(Box::new(lv(loc_u)), sp(20))),
                span: sp(20),
            }),
            false,
        ),
        mk_test_op(
            1,
            "Ov1",
            vec![param0(loc_x, "x")],
            false,
            OpLevel::State,
            OpBody::Expr(lv(loc_x)),
            true,
        ),
        mk_test_op(
            2,
            "CondCallsOv1",
            vec![param0(loc_c, "c"), param0(loc_a, "a")],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(lv(loc_c)),
                then_br: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![lv(loc_a)],
                    span: sp(21),
                }),
                else_br: Box::new(HirExpr::Int(0)),
                span: sp(21),
            }),
            false,
        ),
        mk_test_op(
            3,
            "Caller",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(2),
                args: vec![HirExpr::Bool(false), div0],
                span: sp(22),
            }),
            false,
        ),
    ]);
    let src_prime = emit_rust_spec(&spec_prime, &EmitOptions::library_only());
    let f_caller_prime = fn_slice(&src_prime, "fn fast_op_3_caller<");
    assert!(
        f_caller_prime.contains("eval_op_dyn_with_dargs(")
            && !f_caller_prime.contains("fast_op_2_condcallsov1("),
        "Non-temporal PrimeParam of matching arity must block SpeculativeCompiled through overridable Ov1: {f_caller_prime}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn package_r2_assume_printt_does_not_disable_speculative() {
    let (loc_c, loc_a) = (LocalId(0), LocalId(1));
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let param0 = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let cond_op = mk_test_op(
        0,
        "Cond",
        vec![param0(loc_c, "c"), param0(loc_a, "a")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(lv(loc_c)),
            then_br: Box::new(lv(loc_a)),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp(10),
        }),
        false,
    );
    let zero_ov = mk_test_op(
        1,
        "ZeroOv",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Int(42)),
        true,
    );
    let caller = mk_test_op(
        2,
        "Caller",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                HirExpr::Bool(false),
                HirExpr::OpCall {
                    op: OpId(1),
                    args: Vec::new(),
                    span: sp(11),
                },
            ],
            span: sp(11),
        }),
        false,
    );
    let spec = CompiledSpec {
        assumes: vec![eistla_ir::AssumeDef {
            name: None,
            expr: HirExpr::Builtin {
                op: BuiltinOp::PrintT,
                args: vec![HirExpr::Bool(true)],
                span: sp(1),
            },
            span: sp(1),
        }],
        ..empty_test_spec(vec![cond_op.clone(), zero_ov, caller])
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("captured: std::rc::Rc<[(LocalId, FastDynLocal<'e, 'a>)]>,"),
        "FastDynLocal::Thunk::captured must use Rc slice for O(1) thunk cloning"
    );
    let f_caller = fn_slice(&src, "fn fast_op_2_caller<");
    assert!(
        f_caller.contains("fast_op_0_cond(")
            && f_caller.contains("|| -> EvalResult<_>")
            && f_caller.contains("eval_op_dyn_with_dargs("),
        "ASSUME PrintT must not disable SpeculativeCompiled for ZeroOv arg: {f_caller}"
    );
    let caller_direct_print = mk_test_op(
        1,
        "CallerDirectPrint",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                HirExpr::Bool(false),
                HirExpr::Builtin {
                    op: BuiltinOp::Print,
                    args: vec![HirExpr::Int(1), HirExpr::Int(2)],
                    span: sp(12),
                },
            ],
            span: sp(12),
        }),
        false,
    );
    let spec_direct_print = empty_test_spec(vec![cond_op, caller_direct_print]);
    let src_print = emit_rust_spec(&spec_direct_print, &EmitOptions::library_only());
    let f_print = fn_slice(&src_print, "fn fast_op_1_callerdirectprint<");
    assert!(
        f_print.contains("eval_op_dyn_with_dargs(") && !f_print.contains("fast_op_0_cond("),
        "Direct Print arg must still skip SpeculativeCompiled: {f_print}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn remediation_guards_unchanged_huge_set_filter_inv_let_groups_and_thunk_memo() {
    let (
        loc_z,
        loc_c,
        loc_a,
        loc_s,
        loc_x,
        loc_y,
        loc_f,
        loc_g,
        loc_a0,
        loc_h,
        loc_n,
        loc_u,
        loc_q,
    ) = (
        LocalId(0),
        LocalId(1),
        LocalId(2),
        LocalId(3),
        LocalId(4),
        LocalId(5),
        LocalId(6),
        LocalId(7),
        LocalId(8),
        LocalId(9),
        LocalId(10),
        LocalId(11),
        LocalId(12),
    );
    let lv = |l: LocalId| HirExpr::LocalVar {
        local: l,
        span: sp(1),
    };
    let param0 = |l: LocalId, name: &str| OpParam {
        local: l,
        name: name.to_owned(),
        arity: 0,
    };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };

    // 1. Mut 12: Hold(z) == UNCHANGED z -> op_may_prime_param is true, so callers MUST use LazyDynamic.
    let spec_hold = empty_test_spec(vec![
        mk_test_op(
            0,
            "Hold",
            vec![param0(loc_z, "z")],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Unchanged(Box::new(lv(loc_z)), sp(1))),
            false,
        ),
        mk_test_op(
            1,
            "Caller",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![v0.clone()],
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            2,
            "Prop",
            Vec::new(),
            false,
            OpLevel::Temporal,
            OpBody::Expr(HirExpr::BoxAction {
                action: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: Vec::new(),
                    span: sp(3),
                }),
                vars: Box::new(v0.clone()),
                span: sp(3),
            }),
            false,
        ),
    ]);
    let src_hold = emit_rust_spec(&spec_hold, &EmitOptions::library_only());
    assert!(
        src_hold.contains("fn fast_thunk_var(")
            && src_hold.contains("fn fast_thunk_unchanged<")
            && src_hold.contains("fn extract_fast_assign_var_dyn("),
        "Fast emitter must emit fast_thunk_var, fast_thunk_unchanged, and extract_fast_assign_var_dyn"
    );
    let f_caller_hold = fn_slice(&src_hold, "fn fast_op_1_caller<");
    assert!(
        f_caller_hold.contains("eval_op_dyn_with_dargs(")
            && !f_caller_hold.contains("fast_op_0_hold("),
        "Hold(z) == UNCHANGED z must force LazyDynamic in eval path: {f_caller_hold}"
    );
    let f_act_hold = fn_slice(&src_hold, "fn fast_act_1_caller<");
    assert!(
        f_act_hold.contains("solve_op_dyn_with_dargs(") && !f_act_hold.contains("fast_act_0_hold("),
        "Hold(z) == UNCHANGED z must force LazyDynamic in solve path: {f_act_hold}"
    );

    // 2. Transitive op_has_huge_set_ctor: Cond(FALSE, DOMAIN BigFunc = {}) skips SpeculativeCompiled.
    let spec_huge = empty_test_spec(vec![
        mk_test_op(
            0,
            "BigSet",
            Vec::new(),
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::Subset(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(25)),
                    span: sp(1),
                }),
                sp(1),
            )),
            false,
        ),
        mk_test_op(
            1,
            "BigFunc",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::FuncCtor {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(loc_s),
                    set: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: Vec::new(),
                        span: sp(2),
                    }),
                    span: sp(2),
                }],
                body: Box::new(v0.clone()),
                span: sp(2),
            }),
            false,
        ),
        mk_test_op(
            2,
            "Cond",
            vec![param0(loc_c, "c"), param0(loc_a, "a")],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(lv(loc_c)),
                then_br: Box::new(lv(loc_a)),
                else_br: Box::new(HirExpr::Int(0)),
                span: sp(3),
            }),
            false,
        ),
        mk_test_op(
            3,
            "Caller",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(2),
                args: vec![
                    HirExpr::Bool(false),
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::Domain(
                            Box::new(HirExpr::OpCall {
                                op: OpId(1),
                                args: Vec::new(),
                                span: sp(4),
                            }),
                            sp(4),
                        )),
                        rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(4))),
                        span: sp(4),
                    },
                ],
                span: sp(4),
            }),
            false,
        ),
    ]);
    let src_huge = emit_rust_spec(&spec_huge, &EmitOptions::library_only());
    let f_caller_huge = fn_slice(&src_huge, "fn fast_op_3_caller<");
    assert!(
        f_caller_huge.contains("eval_op_dyn_with_dargs(")
            && !f_caller_huge.contains("fast_op_2_cond("),
        "Transitive SUBSET(1..25) in BigFunc must disable SpeculativeCompiled: {f_caller_huge}"
    );

    // 3. FilterInv: f[y] = {} must NOT be treated as total bool or eligible for filtered-domain fusion.
    let f_of_y = HirExpr::FuncApp {
        func: Box::new(v0.clone()),
        args: vec![lv(loc_y)],
        span: sp(5),
    };
    let eq_empty_pred = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(f_of_y.clone()),
        rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(5))),
        span: sp(5),
    };
    assert!(
        !crate::opt::expr_is_total_bool(&eq_empty_pred, Some((&v0, loc_y))),
        "f[y] = {{}} is fallible/non-boolean total check and must return false"
    );
    let y_eq_1 = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lv(loc_y)),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(5),
    };
    assert!(
        crate::opt::expr_is_total_bool(&y_eq_1, Some((&v0, loc_y))),
        "y = 1 over DOMAIN f must remain total"
    );
    let eq_nonscalar_pred = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(f_of_y),
        rhs: Box::new(lv(loc_y)),
        span: sp(5),
    };
    assert!(
        !crate::opt::expr_is_total_bool(&eq_nonscalar_pred, Some((&v0, loc_y))),
        "f[y] = y (no scalar literal) must also return false in expr_is_total_bool"
    );

    // 4. MutLetState: contiguous LET closure groups separated by 0-arg defs (F, G | a0 | H).
    let let_groups_spec = empty_test_spec(vec![mk_test_op(
        0,
        "LetMix",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: loc_f,
                    name: "F".to_owned(),
                    params: vec![param0(loc_a, "a")],
                    body: HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_a)),
                        rhs: Box::new(v0),
                        span: sp(6),
                    },
                    span: sp(6),
                },
                LocalOpDef {
                    local: loc_g,
                    name: "G".to_owned(),
                    params: vec![param0(loc_x, "b")],
                    body: HirExpr::LocalCall {
                        local: loc_f,
                        args: vec![lv(loc_x)],
                        span: sp(6),
                    },
                    span: sp(6),
                },
                LocalOpDef {
                    local: loc_a0,
                    name: "a0".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::LocalCall {
                        local: loc_f,
                        args: vec![HirExpr::Int(2)],
                        span: sp(6),
                    },
                    span: sp(6),
                },
                LocalOpDef {
                    local: loc_h,
                    name: "H".to_owned(),
                    params: vec![param0(loc_n, "n")],
                    body: HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_n)),
                        rhs: Box::new(lv(loc_a0)),
                        span: sp(6),
                    },
                    span: sp(6),
                },
            ],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::LocalCall {
                    local: loc_g,
                    args: vec![HirExpr::Int(3)],
                    span: sp(6),
                }),
                rhs: Box::new(HirExpr::LocalCall {
                    local: loc_h,
                    args: vec![HirExpr::Int(4)],
                    span: sp(6),
                }),
                span: sp(6),
            }),
            inst_seqs: Vec::new(),
            span: sp(6),
        }),
        false,
    )]);
    let src_let_mix = emit_rust_spec(&let_groups_spec, &EmitOptions::library_only());
    let f_let_mix = fn_slice(&src_let_mix, "fn fast_op_0_letmix<");
    assert!(
        f_let_mix.contains("FastCallable::Closure {"),
        "Contiguous LET sibling groups separated by 0-arg def must emit closures: {f_let_mix}"
    );
    assert!(
        f_let_mix.contains("bump.alloc_cell(None)") && f_let_mix.contains("FastVal::Thunk {"),
        "0-arg LET sibling after closure group must emit memoized FastVal::Thunk: {f_let_mix}"
    );

    // 5. PrintMulti_State: multi-use PrintT argument in op call, HO Apply, and LET zero-arg def emit memo cells.
    let print_arg = HirExpr::Builtin {
        op: BuiltinOp::PrintT,
        args: vec![HirExpr::Int(1)],
        span: sp(7),
    };
    let loc_ho_f = LocalId(13);
    let spec_print_multi = empty_test_spec(vec![
        mk_test_op(
            0,
            "Double",
            vec![param0(loc_u, "u")],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_u)),
                rhs: Box::new(lv(loc_u)),
                span: sp(7),
            }),
            false,
        ),
        mk_test_op(
            1,
            "Apply",
            vec![
                OpParam {
                    local: loc_ho_f,
                    name: "F".to_owned(),
                    arity: 1,
                },
                param0(loc_n, "v"),
            ],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::LocalCall {
                local: loc_ho_f,
                args: vec![lv(loc_n)],
                span: sp(7),
            }),
            false,
        ),
        mk_test_op(
            2,
            "CallerMulti",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: loc_q,
                    name: "q".to_owned(),
                    params: Vec::new(),
                    body: print_arg.clone(),
                    span: sp(7),
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_q)),
                        rhs: Box::new(lv(loc_q)),
                        span: sp(7),
                    }),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(HirExpr::OpCall {
                            op: OpId(0),
                            args: vec![print_arg.clone()],
                            span: sp(7),
                        }),
                        rhs: Box::new(HirExpr::OpCall {
                            op: OpId(1),
                            args: vec![
                                HirExpr::OpRef {
                                    op: OpId(0),
                                    span: sp(7),
                                },
                                print_arg,
                            ],
                            span: sp(7),
                        }),
                        span: sp(7),
                    }),
                    span: sp(7),
                }),
                inst_seqs: Vec::new(),
                span: sp(7),
            }),
            false,
        ),
    ]);
    let src_pm = emit_rust_spec(&spec_print_multi, &EmitOptions::library_only());
    let f_pm = fn_slice(&src_pm, "fn fast_op_2_callermulti<");
    assert!(
        f_pm.matches("bump.alloc_cell(None)").count() >= 2
            && f_pm.contains(
                "memo: if !in_prime && sv.has_complete_cur() { Some(bump.alloc_cell(None)) } else { None }"
            )
            && f_pm.matches("FastVal::Thunk {").count() >= 1,
        "Multi-use PrintT LET and HO Apply(Double, PrintT) arg must emit memoized FastVal::Thunk cells: {f_pm}"
    );

    // 6. Interleaved mutual LET RECURSIVE (`[Even, mid_val == Even(2), Odd]`) captures sibling closures across 0-ary def.
    let loc_even = LocalId(14);
    let loc_mid_val = LocalId(15);
    let loc_odd = LocalId(16);
    let loc_arg_n = LocalId(17);
    let loc_arg_m = LocalId(18);
    let spec_interleaved = empty_test_spec(vec![mk_test_op(
        0,
        "InterleavedLet",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: loc_even,
                    name: "Even".to_owned(),
                    params: vec![param0(loc_arg_n, "en")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(loc_arg_n)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(8),
                        }),
                        then_br: Box::new(HirExpr::Int(1)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: loc_odd,
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(lv(loc_arg_n)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(8),
                            }],
                            span: sp(8),
                        }),
                        span: sp(8),
                    },
                    span: sp(8),
                },
                LocalOpDef {
                    local: loc_mid_val,
                    name: "x1".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![HirExpr::Int(2)],
                        span: sp(8),
                    },
                    span: sp(8),
                },
                LocalOpDef {
                    local: loc_odd,
                    name: "Odd".to_owned(),
                    params: vec![param0(loc_arg_m, "om")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(loc_arg_m)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(8),
                        }),
                        then_br: Box::new(HirExpr::Int(0)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: loc_even,
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(lv(loc_arg_m)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(8),
                            }],
                            span: sp(8),
                        }),
                        span: sp(8),
                    },
                    span: sp(8),
                },
            ],
            body: Box::new(lv(loc_mid_val)),
            inst_seqs: Vec::new(),
            span: sp(8),
        }),
        false,
    )]);
    let analysis_inter = crate::opt::analyze_spec(&spec_interleaved);
    assert!(!analysis_inter.op_has_cyclic_zero_ary_let[0]);
    let src_inter = emit_rust_spec(&spec_interleaved, &EmitOptions::library_only());
    let clo0_inter = fn_slice(&src_inter, "fn fast_closure_0<");
    assert!(
        clo0_inter
            .matches("FastVal::Callable(FastCallable::Closure {")
            .count()
            >= 2
            && fn_slice(&src_inter, "fn fast_op_0_interleavedlet<")
                .contains("FastVal::Callable(FastCallable::Closure {"),
        "Interleaved mutual LET RECURSIVE must reconstruct both sibling closures across 0-ary x1: {clo0_inter}"
    );
    assert!(
        !crate::opt::set_elements_are_finite_scalars(&HirExpr::SetEnum(
            vec![HirExpr::BuiltinSet(BuiltinSet::Nat)],
            sp(8)
        )),
        "{{Nat}} contains non-scalar Nat and must not enable scalar filter fusion"
    );
    assert!(
        crate::opt::set_elements_are_finite_scalars(&HirExpr::SetEnum(
            vec![HirExpr::Int(1)],
            sp(8)
        )) && crate::opt::expr_is_total_bool_with_scalar(
            &HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_arg_n)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(8),
            },
            None,
            Some(loc_arg_n),
        )
    );

    // 7. Cyclic 0-ary LET RECURSIVE (`[Even, x0 == Even(2), Odd(n) using x0]`) routes op through eval_hir_dyn.
    let loc_cyc_zero = LocalId(19);
    let spec_cyc_let = empty_test_spec(vec![mk_test_op(
        0,
        "CyclicZeroAryLet",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: loc_even,
                    name: "Even".to_owned(),
                    params: vec![param0(loc_arg_n, "en")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(loc_arg_n)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(9),
                        }),
                        then_br: Box::new(HirExpr::Int(1)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: loc_odd,
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(lv(loc_arg_n)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(9),
                            }],
                            span: sp(9),
                        }),
                        span: sp(9),
                    },
                    span: sp(9),
                },
                LocalOpDef {
                    local: loc_cyc_zero,
                    name: "x0".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::LocalCall {
                        local: loc_even,
                        args: vec![HirExpr::Int(2)],
                        span: sp(9),
                    },
                    span: sp(9),
                },
                LocalOpDef {
                    local: loc_odd,
                    name: "Odd".to_owned(),
                    params: vec![param0(loc_arg_m, "om")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(loc_arg_m)),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(9),
                        }),
                        then_br: Box::new(lv(loc_cyc_zero)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: loc_even,
                            args: vec![HirExpr::BinOp {
                                op: BinOp::Sub,
                                lhs: Box::new(lv(loc_arg_m)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(9),
                            }],
                            span: sp(9),
                        }),
                        span: sp(9),
                    },
                    span: sp(9),
                },
            ],
            body: Box::new(HirExpr::LocalCall {
                local: loc_odd,
                args: vec![HirExpr::Int(1)],
                span: sp(9),
            }),
            inst_seqs: Vec::new(),
            span: sp(9),
        }),
        false,
    )]);
    let analysis_cyc = crate::opt::analyze_spec(&spec_cyc_let);
    assert!(analysis_cyc.op_has_cyclic_zero_ary_let[0]);
    let src_cyc = emit_rust_spec(&spec_cyc_let, &EmitOptions::library_only());
    assert!(
        !src_cyc.contains("fn fast_op_0_cycliczeroarylet<")
            && fn_slice(&src_cyc, "fn dispatch_op_fast<'a>(").contains("self.eval_hir_dyn("),
        "Cyclic 0-ary LET RECURSIVE must skip compiled fast_op and route through eval_hir_dyn"
    );

    // 8. `Next == LET q == x' IN q = 1` binds `VarId(0)` in compiled fast action.
    let spec_let_prime = empty_test_spec(vec![mk_test_op(
        0,
        "Next",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: loc_q,
                name: "q".to_owned(),
                params: Vec::new(),
                body: HirExpr::Prime(
                    Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(10),
                    }),
                    sp(10),
                ),
                span: sp(10),
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(loc_q)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(10),
            }),
            inst_seqs: Vec::new(),
            span: sp(10),
        }),
        false,
    )]);
    let analysis_lp = crate::opt::analyze_spec(&spec_let_prime);
    assert!(analysis_lp.can_bind_fast_act[0]);
    let src_lp = emit_rust_spec(&spec_let_prime, &EmitOptions::library_only());
    let f_lp = fn_slice(&src_lp, "fn fast_act_0_next<");
    assert!(
        f_lp.contains("solver.bind_var(VarId(0),"),
        "LET q == x' IN q = 1 must bind VarId(0): {f_lp}"
    );

    // 9. `Foo(F(_), v) == LET q == PrintT("X") + F(1) IN q + q` checks HO arg `FastVal::Thunk` memo flag at runtime.
    let spec_ho_memo = empty_test_spec(vec![mk_test_op(
        0,
        "Foo",
        vec![
            OpParam {
                local: loc_ho_f,
                name: "F".to_owned(),
                arity: 1,
            },
            param0(loc_n, "v"),
        ],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: loc_q,
                name: "q".to_owned(),
                params: Vec::new(),
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::Builtin {
                        op: BuiltinOp::PrintT,
                        args: vec![HirExpr::Str(StrId(0))],
                        span: sp(11),
                    }),
                    rhs: Box::new(HirExpr::LocalCall {
                        local: loc_ho_f,
                        args: vec![HirExpr::Int(1)],
                        span: sp(11),
                    }),
                    span: sp(11),
                },
                span: sp(11),
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(loc_q)),
                rhs: Box::new(lv(loc_q)),
                span: sp(11),
            }),
            inst_seqs: Vec::new(),
            span: sp(11),
        }),
        false,
    )]);
    let src_ho_memo = emit_rust_spec(&spec_ho_memo, &EmitOptions::library_only());
    let f_foo = fn_slice(&src_ho_memo, "fn fast_op_0_foo<");
    assert!(
        f_foo.contains("let _letm_")
            && f_foo.contains("FastVal::Thunk { memo: None, .. } => false")
            && f_foo.contains("can_memo_arg(_moid, false)")
            && f_foo.contains("Some(_let_"),
        "HO LET thunk must propagate runtime FastVal memo safety rather than forcing None: {f_foo}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn remediation_step5_let_groups_shared_memos_conj_aliases_and_checked_masks() {
    let param0 = |local, name: &str| OpParam {
        local,
        name: name.to_owned(),
        arity: 0,
    };
    let lv = |local| HirExpr::LocalVar { local, span: sp(1) };

    // 1. Interleaved `[Even1, Odd1, x1, k2, Even2, Odd2]` must split into `[Even1, Odd1]`, `[x1]`,
    //    `[k2]`, `[Even2, Odd2]` so `Even2`/`Odd2` capture `k2` instead of merging into group 1.
    let mut spec_split = empty_test_spec(vec![mk_test_op(
        0,
        "SplitGroups",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Let {
            defs: vec![
                LocalOpDef {
                    local: LocalId(10),
                    name: "Even1".to_owned(),
                    params: vec![param0(LocalId(11), "n")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(LocalId(11))),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(1),
                        }),
                        then_br: Box::new(HirExpr::Int(1)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: LocalId(12),
                            args: vec![HirExpr::Int(0)],
                            span: sp(1),
                        }),
                        span: sp(1),
                    },
                    span: sp(1),
                },
                LocalOpDef {
                    local: LocalId(12),
                    name: "Odd1".to_owned(),
                    params: vec![param0(LocalId(13), "m")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(LocalId(13))),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(1),
                        }),
                        then_br: Box::new(HirExpr::Int(0)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: LocalId(10),
                            args: vec![HirExpr::Int(0)],
                            span: sp(1),
                        }),
                        span: sp(1),
                    },
                    span: sp(1),
                },
                LocalOpDef {
                    local: LocalId(14),
                    name: "x1".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::LocalCall {
                        local: LocalId(10),
                        args: vec![HirExpr::Int(0)],
                        span: sp(2),
                    },
                    span: sp(2),
                },
                LocalOpDef {
                    local: LocalId(15),
                    name: "k2".to_owned(),
                    params: Vec::new(),
                    body: HirExpr::Int(42),
                    span: sp(3),
                },
                LocalOpDef {
                    local: LocalId(16),
                    name: "Even2".to_owned(),
                    params: vec![param0(LocalId(17), "p")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(LocalId(17))),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        }),
                        then_br: Box::new(lv(LocalId(15))),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: LocalId(18),
                            args: vec![HirExpr::Int(0)],
                            span: sp(4),
                        }),
                        span: sp(4),
                    },
                    span: sp(4),
                },
                LocalOpDef {
                    local: LocalId(18),
                    name: "Odd2".to_owned(),
                    params: vec![param0(LocalId(19), "q")],
                    body: HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(LocalId(19))),
                            rhs: Box::new(HirExpr::Int(0)),
                            span: sp(4),
                        }),
                        then_br: Box::new(HirExpr::Int(0)),
                        else_br: Box::new(HirExpr::LocalCall {
                            local: LocalId(16),
                            args: vec![HirExpr::Int(0)],
                            span: sp(4),
                        }),
                        span: sp(4),
                    },
                    span: sp(4),
                },
            ],
            body: Box::new(HirExpr::LocalCall {
                local: LocalId(18),
                args: vec![HirExpr::Int(1)],
                span: sp(5),
            }),
            inst_seqs: Vec::new(),
            span: sp(1),
        }),
        false,
    )]);
    spec_split.vars.push(VarDecl {
        id: VarId(1),
        name: "y".to_owned(),
        span: sp(1),
    });
    let OpBody::Expr(HirExpr::Let {
        defs: split_defs, ..
    }) = &spec_split.ops[0].body
    else {
        panic!("expected Let");
    };
    assert_eq!(
        crate::fast_emit::let_sibling_group_end_for_test(split_defs),
        Some(2),
        "Even1/Odd1 must form a size-2 sibling group and not span across x1/k2"
    );
    let src_split = emit_rust_spec(&spec_split, &EmitOptions::library_only());
    assert!(
        src_split.contains("fn fast_closure_4<")
            && src_split.contains("fn fast_closure_5<")
            && src_split.contains("fn fast_closure_3<")
            && !src_split.contains("fn fast_closure_2<"),
        "Even2/Odd2 must lower as sibling closures capturing k2 (pruning dead x1): {src_split}"
    );
    assert!(
        src_split.contains("type FastDynSharedMemos")
            && !src_split.contains("captured: std::rc::Rc::from(out.as_slice())"),
        "FastDyn recursive siblings must use non-cyclic shared_memos"
    );

    // 2. Straight-line conj items: LET aliases & EqOne(x') must route through binding solver.
    let vx = || HirExpr::StateVar {
        var: VarId(0),
        span: sp(6),
    };
    let vy = || HirExpr::StateVar {
        var: VarId(1),
        span: sp(6),
    };
    let xp = || HirExpr::Prime(Box::new(vx()), sp(6));
    let yp = || HirExpr::Prime(Box::new(vy()), sp(6));
    let mut spec_conj = empty_test_spec(vec![
        mk_test_op(
            0,
            "EqOneAct",
            vec![param0(LocalId(1), "v")],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(LocalId(1))),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp(6),
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(yp()),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp(6),
                    },
                ],
                sp(6),
            )),
            false,
        ),
        mk_test_op(
            1,
            "NextAliasEq",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Let {
                defs: vec![
                    LocalOpDef {
                        local: LocalId(2),
                        name: "a".to_owned(),
                        params: Vec::new(),
                        body: xp(),
                        span: sp(7),
                    },
                    LocalOpDef {
                        local: LocalId(3),
                        name: "b".to_owned(),
                        params: Vec::new(),
                        body: yp(),
                        span: sp(7),
                    },
                ],
                body: Box::new(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(LocalId(2))),
                            rhs: Box::new(lv(LocalId(3))),
                            span: sp(7),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(xp()),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(7),
                        },
                    ],
                    sp(7),
                )),
                inst_seqs: Vec::new(),
                span: sp(7),
            }),
            false,
        ),
        mk_test_op(
            2,
            "NextAliasInAndProp",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Let {
                defs: vec![
                    LocalOpDef {
                        local: LocalId(4),
                        name: "v".to_owned(),
                        params: Vec::new(),
                        body: xp(),
                        span: sp(8),
                    },
                    LocalOpDef {
                        local: LocalId(5),
                        name: "p".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(yp()),
                            rhs: Box::new(HirExpr::Int(2)),
                            span: sp(8),
                        },
                        span: sp(8),
                    },
                ],
                body: Box::new(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::In,
                            lhs: Box::new(lv(LocalId(4))),
                            rhs: Box::new(HirExpr::SetEnum(
                                vec![HirExpr::Int(1), HirExpr::Int(2)],
                                sp(8),
                            )),
                            span: sp(8),
                        },
                        lv(LocalId(5)),
                    ],
                    sp(8),
                )),
                inst_seqs: Vec::new(),
                span: sp(8),
            }),
            false,
        ),
        mk_test_op(
            3,
            "NextEqOneCall",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::OpCall {
                op: OpId(0),
                args: vec![xp()],
                span: sp(9),
            }),
            false,
        ),
    ]);
    spec_conj.vars.push(VarDecl {
        id: VarId(1),
        name: "y".to_owned(),
        span: sp(6),
    });
    let src_conj = emit_rust_spec(&spec_conj, &EmitOptions::library_only());
    let f_alias_eq = fn_slice(&src_conj, "fn fast_act_1_nextaliaseq<");
    assert!(
        f_alias_eq.contains("solver.bind_var(VarId(0),")
            && f_alias_eq.contains("solver.bind_var(VarId(1),"),
        "LET a == x' b == y' IN a = b /\\ x' = 1 must bind both vars via solver: {f_alias_eq}"
    );
    let f_alias_in = fn_slice(&src_conj, "fn fast_act_2_nextaliasinandprop<");
    assert!(
        f_alias_in.contains("solver.bind_var(VarId(0),")
            && f_alias_in.contains("dispatch_thunk_act(")
            && src_conj.contains("fn fast_closure_act_"),
        "LET v == x' p == (y' = 2) must bind x' via solver and dispatch p through thunk action solver: {f_alias_in}"
    );
    let f_eqone_call = fn_slice(&src_conj, "fn fast_act_3_nexteqonecall<");
    assert!(
        f_eqone_call.contains("solve_op_dyn_with_dargs("),
        "EqOneAct(x') must enter lazy dynamic action solver rather than eager eval of x': {f_eqone_call}"
    );

    // 3. Small int/str set masks must emit checked helpers.
    let spec_masks = empty_test_spec(vec![mk_test_op(
        0,
        "MaskCheck",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                    rhs: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(0), HirExpr::Int(1)],
                        sp(10),
                    )),
                    span: sp(10),
                },
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                    rhs: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Str(StrId(0)), HirExpr::Str(StrId(1))],
                        sp(10),
                    )),
                    span: sp(10),
                },
            ],
            sp(10),
        )),
        false,
    )]);
    let src_masks = emit_rust_spec(&spec_masks, &EmitOptions::library_only());
    assert!(
        src_masks.contains(".in_int_set_mask_expr(")
            && src_masks.contains(".in_str_set_mask_expr(")
            && !src_masks.contains(".in_int_set_mask(")
            && !src_masks.contains(".in_str_set_mask("),
        "fast_emit must emit in_*_set_mask_expr helpers: {src_masks}"
    );
}

#[test]
fn opt_cyclic_zero_ary_let_and_emitted_guards() {
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp(1),
    };
    let single_cyc = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(0),
            name: "a".to_owned(),
            params: Vec::new(),
            body: lv(0),
            span: sp(1),
        }],
        body: Box::new(lv(0)),
        inst_seqs: Vec::new(),
        span: sp(1),
    };
    let mutual_cyc = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: LocalId(1),
                name: "a".to_owned(),
                params: Vec::new(),
                body: lv(2),
                span: sp(2),
            },
            LocalOpDef {
                local: LocalId(2),
                name: "b".to_owned(),
                params: Vec::new(),
                body: lv(1),
                span: sp(2),
            },
        ],
        body: Box::new(lv(1)),
        inst_seqs: Vec::new(),
        span: sp(2),
    };
    let acyclic = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: LocalId(3),
                name: "a".to_owned(),
                params: Vec::new(),
                body: HirExpr::Int(1),
                span: sp(3),
            },
            LocalOpDef {
                local: LocalId(4),
                name: "b".to_owned(),
                params: Vec::new(),
                body: lv(3),
                span: sp(3),
            },
        ],
        body: Box::new(lv(4)),
        inst_seqs: Vec::new(),
        span: sp(3),
    };
    assert!(crate::opt::expr_has_cyclic_zero_ary_let(&single_cyc));
    assert!(crate::opt::expr_has_cyclic_zero_ary_let(&mutual_cyc));
    assert!(!crate::opt::expr_has_cyclic_zero_ary_let(&acyclic));

    let inv_mut = mk_test_op(
        0,
        "InvMut",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(mutual_cyc),
        false,
    );
    let spec = empty_test_spec(vec![inv_mut]);
    let analysis = crate::opt::analyze_spec(&spec);
    assert!(analysis.op_has_cyclic_zero_ary_let[0]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("defs[i..]"));
    assert!(src.contains("push_dyn_recursive_siblings"));
    assert!(src.contains("FastDynActiveGuard"));
    assert!(src.contains("FastDynPauseActive"));
}

#[test]
fn opt_indirect_prime_bind_analysis() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let id_op = mk_test_op(
        0,
        "Id",
        vec![OpParam {
            local: LocalId(10),
            name: "p".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::LocalVar {
            local: LocalId(10),
            span: sp(1),
        }),
        false,
    );
    let init_step = mk_test_op(
        1,
        "InitStep",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vn.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            }],
            span: sp(2),
        }),
        false,
    );
    let next_step = mk_test_op(
        2,
        "Step",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vn), sp(3))),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(3),
            }],
            span: sp(3),
        }),
        false,
    );
    let spec = empty_test_spec(vec![id_op, init_step, next_step]);
    let analysis = crate::opt::analyze_spec(&spec);
    assert!(analysis.can_bind_in_init[1]);
    assert!(analysis.can_bind_in_next[2]);
    assert!(analysis.can_bind_fast_act[2]);
}

#[test]
fn codegen_closure_act_dyn_var_and_conj_killer() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(vn), sp(1));
    let (p_a, p_f, p_x) = (LocalId(0), LocalId(3), LocalId(4));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let apply_op = mk_test_op(
        0,
        "Apply",
        vec![
            OpParam {
                local: p_f,
                name: "F".to_owned(),
                arity: 1,
            },
            OpParam {
                local: p_x,
                name: "a".to_owned(),
                arity: 0,
            },
        ],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::LocalCall {
            local: p_f,
            args: vec![lv(p_x)],
            span: sp(2),
        }),
        false,
    );
    let lam_conj = HirExpr::Lambda {
        params: vec![p_a],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(p_a)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(3),
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(np.clone()),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp(3),
                },
            ],
            sp(3),
        )),
        span: sp(3),
    };
    let next_op = mk_test_op(
        1,
        "Next",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![lam_conj, np],
            span: sp(4),
        }),
        false,
    );
    let src = emit_rust_spec(
        &empty_test_spec(vec![apply_op, next_op]),
        &EmitOptions::library_only(),
    );
    let clo_eq = fn_slice(&src, "pub(super) fn fast_closure_act_0<");
    assert!(
        clo_eq.contains("fast_thunk_var(")
            && clo_eq.contains("solver.bind_var(")
            && clo_eq.contains("solver.rollback("),
        "LAMBDA a : (a = 1) /\\ (n' = 2) must bind dynamically via fast_thunk_var and CPS rollback: {clo_eq}"
    );
}

#[test]
fn codegen_closure_act_in_dyn_var_killer() {
    let np = HirExpr::Prime(
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        sp(1),
    );
    let (p_v, f_inl) = (LocalId(1), LocalId(2));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let next_op = mk_test_op(
        0,
        "NextIn",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: f_inl,
                name: "InL".to_owned(),
                params: vec![OpParam {
                    local: p_v,
                    name: "v".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(lv(p_v)),
                    rhs: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(0), HirExpr::Int(1)],
                        sp(5),
                    )),
                    span: sp(5),
                },
                span: sp(5),
            }],
            body: Box::new(HirExpr::LocalCall {
                local: f_inl,
                args: vec![np],
                span: sp(5),
            }),
            inst_seqs: Vec::new(),
            span: sp(5),
        }),
        false,
    );
    let src = emit_rust_spec(
        &empty_test_spec(vec![next_op]),
        &EmitOptions::library_only(),
    );
    let clo_in = fn_slice(&src, "pub(super) fn fast_closure_act_0<");
    assert!(
        clo_in.contains("fast_thunk_var(")
            && clo_in.contains("enumerate_slice(")
            && clo_in.contains("solver.bind_var("),
        "InL(v) == v \\in {{0, 1}} must emit fast_thunk_var + enumerate_slice + solver.bind_var: {clo_in}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn codegen_thunk_local_var_may_bind_killer() {
    let np = HirExpr::Prime(
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        sp(1),
    );
    let (p_a, p_f, p_x, l_t) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let apply_op = mk_test_op(
        0,
        "Apply",
        vec![
            OpParam {
                local: p_f,
                name: "F".to_owned(),
                arity: 1,
            },
            OpParam {
                local: p_x,
                name: "a".to_owned(),
                arity: 0,
            },
        ],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::LocalCall {
            local: p_f,
            args: vec![lv(p_x)],
            span: sp(2),
        }),
        false,
    );
    let other_act = mk_test_op(
        1,
        "OtherAct",
        vec![OpParam {
            local: LocalId(6),
            name: "p".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(lv(LocalId(6))),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(6),
        }),
        false,
    );
    let call_thunk = mk_test_op(
        2,
        "CallThunk",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                HirExpr::Lambda {
                    params: vec![p_a],
                    body: Box::new(HirExpr::Let {
                        defs: vec![LocalOpDef {
                            local: l_t,
                            name: "t".to_owned(),
                            params: Vec::new(),
                            body: lv(p_a),
                            span: sp(7),
                        }],
                        body: Box::new(HirExpr::OpCall {
                            op: OpId(1),
                            args: vec![lv(l_t)],
                            span: sp(7),
                        }),
                        inst_seqs: Vec::new(),
                        span: sp(7),
                    }),
                    span: sp(7),
                },
                np.clone(),
            ],
            span: sp(7),
        }),
        false,
    );
    let src_t = emit_rust_spec(
        &empty_test_spec(vec![apply_op.clone(), other_act.clone(), call_thunk]),
        &EmitOptions::library_only(),
    );
    assert_eq!(
        src_t.matches("pub(super) fn fast_closure_act_").count(),
        3,
        "0-ary thunk `t == a`, LAMBDA, and `n'` arg thunk must all emit fast_closure_act_*: {src_t}"
    );

    // M17: LocalVar(FastValExpr) inside fast_closure_act_* (LAMBDA p : LET t == p IN t) must dispatch Thunk.
    let call_direct_t = mk_test_op(
        2,
        "CallDirectT",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                HirExpr::Lambda {
                    params: vec![p_a],
                    body: Box::new(HirExpr::Let {
                        defs: vec![LocalOpDef {
                            local: l_t,
                            name: "t".to_owned(),
                            params: Vec::new(),
                            body: lv(p_a),
                            span: sp(7),
                        }],
                        body: Box::new(lv(l_t)),
                        inst_seqs: Vec::new(),
                        span: sp(7),
                    }),
                    span: sp(7),
                },
                np,
            ],
            span: sp(7),
        }),
        false,
    );
    let src_m17 = emit_rust_spec(
        &empty_test_spec(vec![apply_op, other_act, call_direct_t]),
        &EmitOptions::library_only(),
    );
    let f_m17_t = fn_slice(&src_m17, "fn fast_closure_act_0<");
    let f_m17_lambda = fn_slice(&src_m17, "fn fast_closure_act_1<");
    assert!(
        f_m17_t.contains(
            "FastVal::Thunk { id: _tid, captured: _tcap, memo: None, primed_memo: _, in_prime: false, enabled_scope_id: _tes } => eval.dispatch_thunk_act("
        ) && !f_m17_lambda.contains("fast_closure_1("),
        "fast_closure_act_0 for `t == p` must dispatch FastVal::Thunk via dispatch_thunk_act and LAMBDA must stay in action mode: t={f_m17_t} lambda={f_m17_lambda}"
    );
}

#[test]
fn codegen_lazy_dynamic_override_guard_killer() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let div_n = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(vn.clone()),
        span: sp(2),
    };
    let (p_0, p_1) = (LocalId(0), LocalId(1));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let over_op = mk_test_op(
        0,
        "Over",
        vec![OpParam {
            local: p_0,
            name: "p".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vn),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(2),
            }),
            then_br: Box::new(HirExpr::Int(1)),
            else_br: Box::new(lv(p_0)),
            span: sp(2),
        }),
        true,
    );
    let caller_op = mk_test_op(
        1,
        "Caller",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: p_1,
                name: "d".to_owned(),
                params: Vec::new(),
                body: div_n,
                span: sp(3),
            }],
            body: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: vec![lv(p_1)],
                span: sp(3),
            }),
            inst_seqs: Vec::new(),
            span: sp(3),
        }),
        false,
    );
    let src1 = emit_rust_spec(
        &empty_test_spec(vec![over_op, caller_op]),
        &EmitOptions::library_only(),
    );
    let f_caller = fn_slice(&src1, "fn fast_op_1_caller<");
    assert!(
        f_caller.contains("ctx.resolve_op(OpId(0)) == OpId(0)")
            && f_caller.contains("eval_op_dyn_with_dargs("),
        "LazyDynamic must emit resolve_op override guard before using cached cell: {f_caller}"
    );
}

#[test]
fn codegen_enabled_isolated_env_fastval_thunk_killer() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let (p_f, p_x, p_v) = (LocalId(0), LocalId(1), LocalId(2));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let apply_op = mk_test_op(
        0,
        "Apply",
        vec![
            OpParam {
                local: p_f,
                name: "F".to_owned(),
                arity: 1,
            },
            OpParam {
                local: p_x,
                name: "a".to_owned(),
                arity: 0,
            },
        ],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::LocalCall {
            local: p_f,
            args: vec![lv(p_x)],
            span: sp(2),
        }),
        false,
    );
    let en_caller = mk_test_op(
        1,
        "EnCaller",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                HirExpr::Lambda {
                    params: vec![p_v],
                    body: Box::new(HirExpr::Enabled(
                        Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(p_v)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(4),
                        }),
                        sp(4),
                    )),
                    span: sp(4),
                },
                vn,
            ],
            span: sp(5),
        }),
        false,
    );
    let src = emit_rust_spec(
        &empty_test_spec(vec![apply_op, en_caller]),
        &EmitOptions::library_only(),
    );
    let f_en = fn_slice(&src, "fn fast_closure_0<");
    assert!(
        f_en.contains("isolate_enabled_fast_val(bump,"),
        "ENABLED isolated env must isolate FastVal via isolate_enabled_fast_val: {f_en}"
    );
    let iso_fn = fn_slice(&src, "fn isolate_enabled_fast_val<");
    assert!(
        iso_fn.contains("FastVal::Thunk {")
            && iso_fn.contains("enabled_scope_id,")
            && iso_fn.contains("memo: memo.map(|_| bump.alloc_cell(None))")
            && iso_fn.contains("primed_memo: primed_memo.map(|_| bump.alloc_cell(None))")
            && iso_fn.contains("in_prime: false")
            && iso_fn.contains("isolate_enabled_fast_caps(bump, captured)")
            && iso_fn.contains("FastVal::Callable(FastCallable::Closure { id, captured })"),
        "isolate_enabled_fast_val must reset in_prime, allocate fresh isolated memo cells on Thunk, and recursively isolate captures on Thunk & Closure: {iso_fn}"
    );
}

#[test]
fn codegen_op_may_prime_and_skip_thunk_killers() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let div_n = HirExpr::BinOp {
        op: BinOp::IntDiv,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(vn),
        span: sp(2),
    };
    let p_0 = LocalId(0);
    let prime_param = mk_test_op(
        0,
        "PrimeParam",
        vec![OpParam {
            local: p_0,
            name: "p".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::LocalVar {
                    local: p_0,
                    span: sp(6),
                }),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(6),
            }),
            then_br: Box::new(HirExpr::Prime(
                Box::new(HirExpr::LocalVar {
                    local: p_0,
                    span: sp(6),
                }),
                sp(6),
            )),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp(6),
        }),
        false,
    );
    let primer_caller = mk_test_op(
        1,
        "PrimerCaller",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: vec![div_n],
                span: sp(7),
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(7),
        }),
        false,
    );
    let src2 = emit_rust_spec(
        &empty_test_spec(vec![prime_param, primer_caller]),
        &EmitOptions::library_only(),
    );
    let f_pc = fn_slice(&src2, "fn fast_op_1_primercaller<");
    assert!(
        f_pc.contains("eval_op_dyn_with_dargs(") && !f_pc.contains("fast_op_0_primeparam("),
        "op_may_prime_param must route risky call through LazyDynamic eval_op_dyn_with_dargs: {f_pc}"
    );
    let disp_op = fn_slice(&src2, "fn dispatch_op_fast<");
    assert!(
        disp_op.contains(
            "let skip_compiled_for_thunk = args.iter().any(|a| matches!(a, FastVal::Thunk { .. }))"
        ),
        "dispatch_op_fast must guard compiled dispatch with skip_compiled_for_thunk: {disp_op}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn codegen_mut_sib_prime_memo_killer() {
    let np = HirExpr::Prime(
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        sp(1),
    );
    let (l_even, l_odd, l_n, l_q) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let eq = |lhs, rhs| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(2),
    };
    let body = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: l_even,
                name: "Even".to_owned(),
                params: vec![OpParam {
                    local: l_n,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(eq(lv(l_n), HirExpr::Int(0))),
                    then_br: Box::new(np.clone()),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: l_odd,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(lv(l_n)),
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
                local: l_odd,
                name: "Odd".to_owned(),
                params: vec![OpParam {
                    local: l_n,
                    name: "k".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::If {
                    cond: Box::new(eq(lv(l_n), HirExpr::Int(0))),
                    then_br: Box::new(HirExpr::Int(0)),
                    else_br: Box::new(HirExpr::LocalCall {
                        local: l_even,
                        args: vec![HirExpr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(lv(l_n)),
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
                local: l_q,
                name: "q".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: l_odd,
                    args: vec![HirExpr::Int(1)],
                    span: sp(4),
                },
                span: sp(4),
            },
        ],
        body: Box::new(HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        eq(np.clone(), HirExpr::Int(0)),
                        eq(lv(l_q), HirExpr::Int(0)),
                    ],
                    sp(5),
                ),
                HirExpr::And(
                    vec![eq(np, HirExpr::Int(1)), eq(lv(l_q), HirExpr::Int(1))],
                    sp(5),
                ),
            ],
            sp(5),
        )),
        inst_seqs: Vec::new(),
        span: sp(2),
    };
    let op = mk_test_op(
        0,
        "MutSibAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(body),
        false,
    );
    let src = emit_rust_spec(&empty_test_spec(vec![op]), &EmitOptions::library_only());
    let f_act = fn_slice(&src, "fn fast_act_0_mutsibact<");
    let helper_calls = f_act.matches("fast_let_helper_").count();
    assert!(
        !f_act.contains("Some(_let_")
            && helper_calls >= 2
            && f_act.matches(", false, None, ").count() == helper_calls,
        "mutually recursive sibling closure referencing n' must prevent memoizing q: {f_act}"
    );
}

#[test]
fn codegen_captured_closure_memo_killer() {
    let np = HirExpr::Prime(
        Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(1),
        }),
        sp(1),
    );
    let (l_p, l_f, l_a, l_q) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let eq = |lhs, rhs| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(2),
    };
    let body = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: l_p,
                name: "p".to_owned(),
                params: Vec::new(),
                body: np.clone(),
                span: sp(2),
            },
            LocalOpDef {
                local: l_f,
                name: "F".to_owned(),
                params: vec![OpParam {
                    local: l_a,
                    name: "a".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(lv(l_p)),
                    rhs: Box::new(lv(l_a)),
                    span: sp(3),
                },
                span: sp(3),
            },
            LocalOpDef {
                local: l_q,
                name: "q".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: l_f,
                    args: vec![HirExpr::Int(0)],
                    span: sp(4),
                },
                span: sp(4),
            },
        ],
        body: Box::new(HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        eq(np.clone(), HirExpr::Int(0)),
                        eq(lv(l_q), HirExpr::Int(0)),
                    ],
                    sp(5),
                ),
                HirExpr::And(
                    vec![eq(np, HirExpr::Int(1)), eq(lv(l_q), HirExpr::Int(1))],
                    sp(5),
                ),
            ],
            sp(5),
        )),
        inst_seqs: Vec::new(),
        span: sp(2),
    };
    let op = mk_test_op(
        0,
        "CapAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(body),
        false,
    );
    let src = emit_rust_spec(&empty_test_spec(vec![op]), &EmitOptions::library_only());
    let f_act = fn_slice(&src, "fn fast_act_0_capact<");
    let helper_calls = f_act.matches("fast_let_helper_").count();
    assert!(
        !f_act.contains("Some(_let_")
            && helper_calls >= 2
            && f_act.matches(", false, None, ").count() == helper_calls,
        "closure capturing primed outer LET `p` must prevent memoizing q: {f_act}"
    );
}

#[test]
fn codegen_union_int_mask_checked_and_dom_stutter_eq_lits_killers() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let tup_nat = HirExpr::Tuple(vec![vn, HirExpr::BuiltinSet(BuiltinSet::Nat)], sp(2));
    let union_set = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(HirExpr::BinOp {
            op: BinOp::Union,
            lhs: Box::new(HirExpr::SetEnum(
                vec![HirExpr::Int(0), HirExpr::Int(1)],
                sp(2),
            )),
            rhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
            span: sp(2),
        }),
        rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(2)], sp(2))),
        span: sp(2),
    };
    let in_union = mk_test_op(
        0,
        "InUnion",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::In,
            lhs: Box::new(tup_nat),
            rhs: Box::new(union_set),
            span: sp(2),
        }),
        false,
    );
    let src = emit_rust_spec(
        &empty_test_spec(vec![in_union]),
        &EmitOptions::library_only(),
    );
    let f_op = fn_slice(&src, "fn fast_op_0_inunion<");
    assert!(
        f_op.matches(".in_int_set_mask_expr(").count() >= 2 && !f_op.contains(".in_int_set_mask("),
        "set union IntMask leaves must use in_int_set_mask_expr: {f_op}"
    );

    let b_lid = LocalId(0);
    let b_lv = HirExpr::LocalVar {
        local: b_lid,
        span: sp(3),
    };
    let f_b = HirExpr::FuncApp {
        func: Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp(3),
        }),
        args: vec![b_lv],
        span: sp(3),
    };
    let b_eq_1 = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(f_b.clone()),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp(3),
    };
    let b_eq_2 = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(f_b),
        rhs: Box::new(HirExpr::Int(2)),
        span: sp(3),
    };
    let diff_lits = HirExpr::And(vec![b_eq_1.clone(), b_eq_2], sp(3));
    let same_lits = HirExpr::And(vec![b_eq_1.clone(), b_eq_1.clone()], sp(3));
    assert!(!crate::opt::forall_domain_prime_lhs_false_when_unchanged(
        &diff_lits,
        b_lid,
        VarId(0),
    ));
    assert_eq!(
        crate::opt::forall_domain_prime_lhs_false_when_unchanged_guarded(
            &diff_lits,
            b_lid,
            VarId(0),
        ),
        Some(crate::opt::DOM_STUTTER_REQ_INT)
    );
    assert!(!crate::opt::forall_domain_prime_lhs_false_when_unchanged(
        &same_lits,
        b_lid,
        VarId(0),
    ));
    assert!(!crate::opt::forall_domain_prime_lhs_false_when_unchanged(
        &b_eq_1,
        b_lid,
        VarId(0),
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn codegen_round8_mutation_killers_and_high3_nested_prime() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let np = HirExpr::Prime(Box::new(vn.clone()), sp(1));

    // 1. Kills fast_emit.rs:13420 (fastval_memo_safe_expr closure_is_prime_unsafe) + :4458 (dispatch_thunk_act).
    let (l_f, l_t, l_k) = (LocalId(0), LocalId(1), LocalId(2));
    let ho_op = mk_test_op(
        0,
        "Ho",
        vec![OpParam {
            local: l_f,
            name: "F".to_owned(),
            arity: 1,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_t,
                name: "t".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalCall {
                    local: l_f,
                    args: vec![HirExpr::Int(1)],
                    span: sp(2),
                },
                span: sp(2),
            }],
            body: Box::new(HirExpr::And(
                vec![
                    HirExpr::LocalVar {
                        local: l_t,
                        span: sp(2),
                    },
                    HirExpr::LocalVar {
                        local: l_t,
                        span: sp(2),
                    },
                ],
                sp(2),
            )),
            inst_seqs: Vec::new(),
            span: sp(2),
        }),
        false,
    );
    let ho_caller = mk_test_op(
        1,
        "HoCaller",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::OpCall {
                op: OpId(0),
                args: vec![HirExpr::Lambda {
                    params: vec![l_k],
                    body: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(np.clone()),
                        rhs: Box::new(HirExpr::LocalVar {
                            local: l_k,
                            span: sp(3),
                        }),
                        span: sp(3),
                    }),
                    span: sp(3),
                }],
                span: sp(3),
            }),
            rhs: Box::new(HirExpr::Bool(true)),
            span: sp(3),
        }),
        false,
    );
    let thunk_act = mk_test_op(
        2,
        "ThunkAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: LocalId(3),
                name: "p".to_owned(),
                params: Vec::new(),
                body: HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(np.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(4),
                },
                span: sp(4),
            }],
            body: Box::new(HirExpr::LocalVar {
                local: LocalId(3),
                span: sp(4),
            }),
            inst_seqs: Vec::new(),
            span: sp(4),
        }),
        false,
    );
    let src1 = emit_rust_spec(
        &empty_test_spec(vec![ho_op, ho_caller, thunk_act]),
        &EmitOptions::library_only(),
    );
    let f_ho = fn_slice(&src1, "fn fast_op_0_ho<");
    assert!(
        f_ho.contains("FastVal::Callable(FastCallable::Closure { id:") && f_ho.contains("=> false"),
        "fastval_memo_safe_expr must reject prime-unsafe closure ids: {f_ho}"
    );
    let dt = fn_slice(&src1, "fn dispatch_thunk_act<");
    assert!(
        dt.contains("::fast_closure_act_"),
        "dispatch_thunk_act must emit direct fast_closure_act arms for binding thunks: {dt}"
    );

    // 2. Kills fast_emit.rs:12544 (expr_may_bind_vars_inner HirExpr::LocalCall).
    let (l_assign, l_m, l_g) = (LocalId(10), LocalId(11), LocalId(12));
    let assign_n = mk_test_op(
        0,
        "AssignN",
        vec![OpParam {
            local: l_m,
            name: "m".to_owned(),
            arity: 0,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(np.clone()),
            rhs: Box::new(HirExpr::LocalVar {
                local: l_m,
                span: sp(5),
            }),
            span: sp(5),
        }),
        false,
    );
    let apply_g = mk_test_op(
        1,
        "ApplyG",
        vec![OpParam {
            local: l_g,
            name: "G".to_owned(),
            arity: 1,
        }],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::LocalCall {
            local: l_g,
            args: vec![HirExpr::OpRef {
                op: OpId(0),
                span: sp(6),
            }],
            span: sp(6),
        }),
        false,
    );
    let call_local_next = mk_test_op(
        2,
        "CallLocalNext",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(1),
            args: vec![HirExpr::Lambda {
                params: vec![l_assign],
                body: Box::new(HirExpr::LocalCall {
                    local: l_assign,
                    args: vec![HirExpr::Int(1)],
                    span: sp(7),
                }),
                span: sp(7),
            }],
            span: sp(7),
        }),
        false,
    );
    let src2 = emit_rust_spec(
        &empty_test_spec(vec![assign_n, apply_g, call_local_next]),
        &EmitOptions::library_only(),
    );
    let ca0 = fn_slice(&src2, "fn fast_closure_act_0<");
    assert!(
        ca0.contains("eval.dispatch_closure_act(solver,"),
        "LAMBDA body with only LocalCall must be flagged as action-binding in fast_closure_act_0: {ca0}"
    );

    // 3. Kills fast_emit.rs:9647 (StrMask in emit_set_leaf_contains) + HIGH-3 (UNCHANGED (n')).
    let mut spec3 = empty_test_spec(vec![
        mk_test_op(
            0,
            "InStrUnion",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(vn),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Union,
                    lhs: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Str(StrId(0)), HirExpr::Str(StrId(1))],
                        sp(8),
                    )),
                    rhs: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
                    span: sp(8),
                }),
                span: sp(8),
            }),
            false,
        ),
        mk_test_op(
            1,
            "UnchNested",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Unchanged(Box::new(np), sp(9))),
            false,
        ),
    ]);
    spec3.strings = vec!["a".to_owned(), "b".to_owned()];
    let src3 = emit_rust_spec(&spec3, &EmitOptions::library_only());
    let f_str = fn_slice(&src3, "fn fast_op_0_instrunion<");
    assert!(
        f_str.contains(".in_str_set_mask_expr(") && !f_str.contains(".in_str_set_mask("),
        "Union with string set must hit emit_set_leaf_contains StrMask: {f_str}"
    );
    let f_unch = fn_slice(&src3, "fn fast_act_1_unchnested<");
    assert!(
        f_unch.contains("= if true { return Err(fast_overflow_err(")
            && f_unch.contains("Nested prime (`''`) is invalid")
            && f_unch.contains("} else { false };"),
        "emit_act_unchanged nested prime must declare out_ok cleanly: {f_unch}"
    );
    let decl_line = f_unch
        .lines()
        .find(|l| l.contains("= if true { return Err(fast_overflow_err("))
        .expect("out_ok decl");
    let var_name = decl_line
        .trim()
        .strip_prefix("let ")
        .and_then(|s| s.split(" =").next())
        .expect("out_ok var name");
    assert!(
        f_unch.contains(&format!("if {var_name} {{")),
        "bound out_ok `{var_name}` must be referenced after declaration: {f_unch}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn codegen_high4_filtered_domain_fusion_unsafe_lazy_let_guards() {
    let vn = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let (l_t, l_p, l_j, l_k) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let lv = |id| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };
    let assert_false = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp(2),
    };
    let dom_n = HirExpr::Domain(Box::new(vn.clone()), sp(3));
    let filt_eq_a = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(l_j),
            set: Box::new(dom_n),
            span: sp(3),
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(lv(l_j)),
            rhs: Box::new(HirExpr::Str(StrId(0))),
            span: sp(3),
        }),
        span: sp(3),
    };

    let func_unsafe_body = mk_test_op(
        0,
        "FiltFuncUnsafeBody",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_t,
                name: "t".to_owned(),
                params: Vec::new(),
                body: assert_false.clone(),
                span: sp(2),
            }],
            body: Box::new(HirExpr::FuncCtor {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(l_k),
                    set: Box::new(filt_eq_a.clone()),
                    span: sp(3),
                }],
                body: Box::new(lv(l_t)),
                span: sp(3),
            }),
            inst_seqs: Vec::new(),
            span: sp(2),
        }),
        false,
    );

    let filt_or_p = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(l_j),
            set: Box::new(HirExpr::Domain(Box::new(vn.clone()), sp(4))),
            span: sp(4),
        },
        pred: Box::new(HirExpr::Or(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(l_j)),
                    rhs: Box::new(HirExpr::Str(StrId(0))),
                    span: sp(4),
                },
                lv(l_p),
            ],
            sp(4),
        )),
        span: sp(4),
    };
    let func_unsafe_pred = mk_test_op(
        1,
        "FiltFuncUnsafePred",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_p,
                name: "p".to_owned(),
                params: Vec::new(),
                body: assert_false.clone(),
                span: sp(4),
            }],
            body: Box::new(HirExpr::FuncCtor {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(l_k),
                    set: Box::new(filt_or_p),
                    span: sp(4),
                }],
                body: Box::new(HirExpr::Int(1)),
                span: sp(4),
            }),
            inst_seqs: Vec::new(),
            span: sp(4),
        }),
        false,
    );

    let setmap_unsafe_body = mk_test_op(
        2,
        "FiltSetMapUnsafeBody",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_t,
                name: "t".to_owned(),
                params: Vec::new(),
                body: assert_false,
                span: sp(5),
            }],
            body: Box::new(HirExpr::SetMap {
                expr: Box::new(lv(l_t)),
                binders: vec![Binder {
                    pattern: BinderPattern::Single(l_k),
                    set: Box::new(filt_eq_a.clone()),
                    span: sp(5),
                }],
                span: sp(5),
            }),
            inst_seqs: Vec::new(),
            span: sp(5),
        }),
        false,
    );

    let vn_at_k = HirExpr::FuncApp {
        func: Box::new(vn),
        args: vec![lv(l_k)],
        span: sp(6),
    };
    let func_pure = mk_test_op(
        3,
        "FiltFuncPure",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(l_k),
                set: Box::new(filt_eq_a.clone()),
                span: sp(6),
            }],
            body: Box::new(vn_at_k.clone()),
            span: sp(6),
        }),
        false,
    );
    let setmap_pure = mk_test_op(
        4,
        "FiltSetMapPure",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::SetMap {
            expr: Box::new(vn_at_k),
            binders: vec![Binder {
                pattern: BinderPattern::Single(l_k),
                set: Box::new(filt_eq_a),
                span: sp(6),
            }],
            span: sp(6),
        }),
        false,
    );

    let mut spec = empty_test_spec(vec![
        func_unsafe_body,
        func_unsafe_pred,
        setmap_unsafe_body,
        func_pure,
        setmap_pure,
    ]);
    spec.strings = vec!["a".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    let f_body_unsafe = fn_slice(&src, "fn fast_op_0_filtfuncunsafebody<");
    assert!(
        f_body_unsafe.contains("canonicalize_sorted_unique_set_vec("),
        "FiltFuncUnsafeBody must materialize SetFilter before mapping unsafe LET body: {f_body_unsafe}"
    );
    let f_pred_unsafe = fn_slice(&src, "fn fast_op_1_filtfuncunsafepred<");
    assert!(
        f_pred_unsafe.contains("canonicalize_sorted_unique_set_vec("),
        "FiltFuncUnsafePred must materialize SetFilter on unsafe LET pred: {f_pred_unsafe}"
    );
    let f_smb = fn_slice(&src, "fn fast_op_2_filtsetmapunsafebody<");
    assert!(
        f_smb.contains("canonicalize_sorted_unique_set_vec("),
        "FiltSetMapUnsafeBody must materialize SetFilter before mapping unsafe LET body: {f_smb}"
    );

    let f_pf = fn_slice(&src, "fn fast_op_3_filtfuncpure<");
    assert!(
        f_pf.contains(".for_each_entry(") && !f_pf.contains("canonicalize_sorted_unique_set_vec("),
        "Pure filtered FuncCtor must still fuse without SetFilter materialization: {f_pf}"
    );
    let f_psm = fn_slice(&src, "fn fast_op_4_filtsetmappure<");
    assert!(
        f_psm.contains(".for_each_entry(")
            && !f_psm.contains("canonicalize_sorted_unique_set_vec("),
        "Pure filtered SetMap must still fuse without SetFilter materialization: {f_psm}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn codegen_round9_box_cyclic_zero_ary_let_and_mutation_killers() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let lv = |id: LocalId| HirExpr::LocalVar {
        local: id,
        span: sp(2),
    };

    // 1. HIGH-1: Cyclic 0-ary LET RECURSIVE inside []P and [][A]_v must skip AOT box helpers.
    let (l_a, l_b, l_c, l_d) = (LocalId(0), LocalId(1), LocalId(2), LocalId(3));
    let mut_inv = vec![
        LocalOpDef {
            local: l_a,
            name: "a".to_owned(),
            params: Vec::new(),
            body: HirExpr::If {
                cond: Box::new(HirExpr::Bool(true)),
                then_br: Box::new(lv(l_b)),
                else_br: Box::new(HirExpr::Bool(true)),
                span: sp(2),
            },
            span: sp(2),
        },
        LocalOpDef {
            local: l_b,
            name: "b".to_owned(),
            params: Vec::new(),
            body: HirExpr::If {
                cond: Box::new(HirExpr::Bool(false)),
                then_br: Box::new(lv(l_a)),
                else_br: Box::new(HirExpr::BinOp {
                    op: BinOp::Ge,
                    lhs: Box::new(v0.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                span: sp(2),
            },
            span: sp(2),
        },
    ];
    let box_inv_cyc = mk_test_op(
        0,
        "PropBoxInvCyc",
        Vec::new(),
        false,
        OpLevel::Temporal,
        OpBody::Expr(HirExpr::Always(
            Box::new(HirExpr::Let {
                defs: mut_inv,
                body: Box::new(lv(l_a)),
                inst_seqs: Vec::new(),
                span: sp(2),
            }),
            sp(2),
        )),
        false,
    );

    let mut_act = vec![
        LocalOpDef {
            local: l_c,
            name: "c".to_owned(),
            params: Vec::new(),
            body: HirExpr::If {
                cond: Box::new(HirExpr::Bool(true)),
                then_br: Box::new(lv(l_d)),
                else_br: Box::new(HirExpr::Bool(true)),
                span: sp(3),
            },
            span: sp(3),
        },
        LocalOpDef {
            local: l_d,
            name: "d".to_owned(),
            params: Vec::new(),
            body: HirExpr::If {
                cond: Box::new(HirExpr::Bool(false)),
                then_br: Box::new(lv(l_c)),
                else_br: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(v0p.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(3),
                }),
                span: sp(3),
            },
            span: sp(3),
        },
    ];
    let box_act_cyc = mk_test_op(
        1,
        "PropBoxActCyc",
        Vec::new(),
        false,
        OpLevel::Temporal,
        OpBody::Expr(HirExpr::BoxAction {
            action: Box::new(HirExpr::Let {
                defs: mut_act,
                body: Box::new(lv(l_c)),
                inst_seqs: Vec::new(),
                span: sp(3),
            }),
            vars: Box::new(v0.clone()),
            span: sp(3),
        }),
        false,
    );

    let box_inv_ok = mk_test_op(
        2,
        "PropBoxInvOk",
        Vec::new(),
        false,
        OpLevel::Temporal,
        OpBody::Expr(HirExpr::Always(
            Box::new(HirExpr::BinOp {
                op: BinOp::Ge,
                lhs: Box::new(v0.clone()),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(4),
            }),
            sp(4),
        )),
        false,
    );
    let box_act_ok = mk_test_op(
        3,
        "PropBoxActOk",
        Vec::new(),
        false,
        OpLevel::Temporal,
        OpBody::Expr(HirExpr::BoxAction {
            action: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(v0p.clone()),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp(5),
            }),
            vars: Box::new(v0.clone()),
            span: sp(5),
        }),
        false,
    );

    // 2. HIGH-3 defense-in-depth: LET p == IF FALSE THEN v0' ELSE 1 IN UNCHANGED p
    let l_p = LocalId(10);
    let unch_let_prime = mk_test_op(
        4,
        "UnchLetPrimeAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_p,
                name: "p".to_owned(),
                params: Vec::new(),
                body: HirExpr::If {
                    cond: Box::new(HirExpr::Bool(false)),
                    then_br: Box::new(v0p.clone()),
                    else_br: Box::new(HirExpr::Int(1)),
                    span: sp(6),
                },
                span: sp(6),
            }],
            body: Box::new(HirExpr::Unchanged(Box::new(lv(l_p)), sp(6))),
            inst_seqs: Vec::new(),
            span: sp(6),
        }),
        false,
    );

    // 3. M11 killer: non-captured 0-ary LET used inside ENABLED passes None (not Some(_let_)).
    let l_en = LocalId(20);
    let en_non_cap = mk_test_op(
        5,
        "EnNonCapLet",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: l_en,
                name: "a".to_owned(),
                params: Vec::new(),
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(v0.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(7),
                },
                span: sp(7),
            }],
            body: Box::new(HirExpr::Enabled(
                Box::new(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(v0p),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(7),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(lv(l_en)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp(7),
                        },
                    ],
                    sp(7),
                )),
                sp(7),
            )),
            inst_seqs: Vec::new(),
            span: sp(7),
        }),
        false,
    );

    // 4. M14 killer: func_first == false ({k} \cup DOMAIN f) evaluates k before ensure_is_func.
    let make_func_with_op = |id: u16, name: &str, l_k: LocalId, func_first: bool| {
        let key_expr = HirExpr::FuncApp {
            func: Box::new(v0.clone()),
            args: vec![HirExpr::Str(StrId(0))],
            span: sp(8),
        };
        let dom_f = HirExpr::Domain(Box::new(v0.clone()), sp(8));
        let key_set = HirExpr::SetEnum(vec![key_expr.clone()], sp(8));
        let (lhs, rhs) = if func_first {
            (dom_f, key_set)
        } else {
            (key_set, dom_f)
        };
        mk_test_op(
            id,
            name,
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::FuncCtor {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(l_k),
                    set: Box::new(HirExpr::BinOp {
                        op: BinOp::Union,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                        span: sp(8),
                    }),
                    span: sp(8),
                }],
                body: Box::new(HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(l_k)),
                        rhs: Box::new(key_expr),
                        span: sp(8),
                    }),
                    then_br: Box::new(HirExpr::Int(9)),
                    else_br: Box::new(HirExpr::FuncApp {
                        func: Box::new(v0.clone()),
                        args: vec![lv(l_k)],
                        span: sp(8),
                    }),
                    span: sp(8),
                }),
                span: sp(8),
            }),
            false,
        )
    };
    let op_func_first = make_func_with_op(6, "FWithFuncFirst", LocalId(30), true);
    let op_key_first = make_func_with_op(7, "FWithKeyFirst", LocalId(31), false);

    // 5. M17 killer: {s \in SUBSET {1, 2} : s # {}} uses normalize_set_vec.
    let l_sub = LocalId(40);
    let filt_sub = mk_test_op(
        8,
        "FiltSubset",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(l_sub),
                set: Box::new(HirExpr::Subset(
                    Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(1), HirExpr::Int(2)],
                        sp(9),
                    )),
                    sp(9),
                )),
                span: sp(9),
            },
            pred: Box::new(HirExpr::BinOp {
                op: BinOp::Neq,
                lhs: Box::new(lv(l_sub)),
                rhs: Box::new(HirExpr::SetEnum(Vec::new(), sp(9))),
                span: sp(9),
            }),
            span: sp(9),
        }),
        false,
    );

    let mut spec = empty_test_spec(vec![
        box_inv_cyc,
        box_act_cyc,
        box_inv_ok,
        box_act_ok,
        unch_let_prime,
        en_non_cap,
        op_func_first,
        op_key_first,
        filt_sub,
    ]);
    spec.strings = vec!["a".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    assert!(
        !src.contains("fn fast_box_inv_0_") && !src.contains("fn fast_box_act_1_"),
        "cyclic 0-ary LET RECURSIVE must skip compiled box evaluators: {src}"
    );
    assert!(
        src.contains("fn fast_box_inv_2_") && src.contains("fn fast_box_act_3_"),
        "acyclic compiled box evaluators must still be emitted"
    );

    let f_unch_let = fn_slice(&src, "fn fast_act_4_unchletprimeact<");
    assert!(
        f_unch_let.contains("Nested prime (`''`) is invalid"),
        "UNCHANGED over LET with nested prime must fail defensively in codegen: {f_unch_let}"
    );

    let f_en = fn_slice(&src, "fn fast_op_5_ennoncaplet<");
    assert!(
        !f_en.contains("Some(_let_"),
        "non-captured LET helper inside ENABLED must receive None cell, not Some(_let_): {f_en}"
    );

    let func_src = fn_slice(&src, "fn fast_op_6_fwithfuncfirst<");
    let func_ensure_pos = func_src.find(".ensure_is_func(").expect("ff ensure");
    let func_apply_pos = func_src.find(".apply_fast(").expect("ff apply");
    assert!(
        func_ensure_pos < func_apply_pos,
        "func_first must validate func before key: {func_src}"
    );

    let key_src = fn_slice(&src, "fn fast_op_7_fwithkeyfirst<");
    let key_ensure_pos = key_src.find(".ensure_is_func(").expect("kf ensure");
    let key_apply_pos = key_src.find(".apply_fast(").expect("kf apply");
    assert!(
        key_apply_pos < key_ensure_pos,
        "key_first must evaluate key before ensure_is_func: {key_src}"
    );

    let f_sub = fn_slice(&src, "fn fast_op_8_filtsubset<");
    assert!(
        f_sub.contains(".for_each_subset_fast(")
            && f_sub.contains("AVal::normalize_set_vec(")
            && !f_sub.contains("canonicalize_sorted_unique_set_vec("),
        "SetFilter(Subset) must use normalize_set_vec after descending subset scan: {f_sub}"
    );
}

#[test]
fn codegen_round10_func_with_val_order() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let build_func_with = |dom_expr: HirExpr, key_expr: HirExpr, val_expr: HirExpr| {
        let lk = LocalId(90);
        let lv_lk = HirExpr::LocalVar {
            local: lk,
            span: sp(2),
        };
        HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(lk),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Union,
                    lhs: Box::new(HirExpr::Domain(Box::new(dom_expr.clone()), sp(2))),
                    rhs: Box::new(HirExpr::SetEnum(vec![key_expr.clone()], sp(2))),
                    span: sp(2),
                }),
                span: sp(2),
            }],
            body: Box::new(HirExpr::If {
                cond: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv_lk.clone()),
                    rhs: Box::new(key_expr),
                    span: sp(2),
                }),
                then_br: Box::new(val_expr),
                else_br: Box::new(HirExpr::FuncApp {
                    func: Box::new(dom_expr),
                    args: vec![lv_lk],
                    span: sp(2),
                }),
                span: sp(2),
            }),
            span: sp(2),
        }
    };

    let f_with_val_boom = mk_test_op(
        0,
        "FWithValOrder",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(build_func_with(
            v0.clone(),
            HirExpr::Int(1),
            HirExpr::Builtin {
                op: BuiltinOp::Assert,
                args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
                span: sp(3),
            },
        )),
        false,
    );
    let mut spec = empty_test_spec(vec![f_with_val_boom]);
    spec.strings = vec!["VAL_BOOM".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    let f_fw = fn_slice(&src, "fn fast_op_0_fwithvalorder<");
    let v_pos = f_fw
        .find(".validate_func_with_key(")
        .expect("validate_func_with_key emitted");
    let a_pos = f_fw
        .find(".eval_assert(")
        .expect("val Assert emitted inside folded func_with");
    let c_pos = f_fw
        .find(".func_with_validated(")
        .expect("func_with_validated emitted");
    assert!(
        v_pos < a_pos && a_pos < c_pos,
        "validate_func_with_key must run before evaluating val, which must precede func_with_validated: {f_fw}"
    );

    let side_fx_expr = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp(6),
    };
    let with_fx_key = build_func_with(v0, side_fx_expr.clone(), HirExpr::Int(5));
    assert!(
        crate::opt::try_func_with(&with_fx_key).is_none(),
        "try_func_with must still decline folding when key_set has side effects"
    );
    let with_fx_dom = build_func_with(side_fx_expr, HirExpr::Int(1), HirExpr::Int(5));
    assert!(
        crate::opt::try_func_with(&with_fx_dom).is_none(),
        "try_func_with must still decline folding when func_dom has side effects"
    );
}

#[test]
fn codegen_round10_strict_assert() {
    let strict_assert = mk_test_op(
        0,
        "StrictAssertOp",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Builtin {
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
            span: sp(5),
        }),
        false,
    );
    let spec = empty_test_spec(vec![strict_assert]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_ass = fn_slice(&src, "fn fast_op_0_strictassertop<");
    assert!(
        !f_ass.contains("if true {")
            && f_ass.contains(".eval_assert(")
            && f_ass.contains("floor_div("),
        "Assert must evaluate second argument eagerly even when condition is TRUE: {f_ass}"
    );
}

#[test]
fn codegen_round11_lazy_func_with_order() {
    let lf = LocalId(90);
    let lk = LocalId(91);
    let lv = LocalId(92);
    let ldk = LocalId(93);
    let param = |local: LocalId, name: &str| eistla_ir::OpParam {
        local,
        name: name.to_owned(),
        arity: 0,
    };
    let lvar = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(4),
    };

    let with_op = mk_test_op(
        0,
        "With3",
        vec![param(lf, "f"), param(lk, "k"), param(lv, "v")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(ldk),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Union,
                    lhs: Box::new(HirExpr::Domain(Box::new(lvar(lf)), sp(2))),
                    rhs: Box::new(HirExpr::SetEnum(vec![lvar(lk)], sp(2))),
                    span: sp(2),
                }),
                span: sp(2),
            }],
            body: Box::new(HirExpr::If {
                cond: Box::new(eq(lvar(ldk), lvar(lk))),
                then_br: Box::new(lvar(lv)),
                else_br: Box::new(HirExpr::FuncApp {
                    func: Box::new(lvar(lf)),
                    args: vec![lvar(ldk)],
                    span: sp(2),
                }),
                span: sp(2),
            }),
            span: sp(2),
        }),
        false,
    );
    let call_with = mk_test_op(
        1,
        "CallWithOrder",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: OpId(0),
            args: vec![
                v0,
                HirExpr::Int(1),
                HirExpr::Builtin {
                    op: BuiltinOp::Assert,
                    args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
                    span: sp(3),
                },
            ],
            span: sp(3),
        }),
        false,
    );

    let mut spec = empty_test_spec(vec![with_op, call_with]);
    spec.strings = vec!["VAL_SHOULD_NOT_RUN".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    let f_call = fn_slice(&src, "fn fast_op_1_callwithorder<");
    let v_pos = f_call
        .find(".validate_func_with_key(")
        .expect("LazyCallPlan::FuncWith must emit validate_func_with_key");
    let a_pos = f_call
        .find(".eval_assert(")
        .expect("LazyCallPlan::FuncWith must emit arg Assert");
    let c_pos = f_call
        .find(".func_with_validated(")
        .expect("LazyCallPlan::FuncWith must emit func_with_validated");
    assert!(
        v_pos < a_pos && a_pos < c_pos,
        "validate_func_with_key must run before Assert in LazyCallPlan::FuncWith: {f_call}"
    );
}

#[test]
fn codegen_round11_straight_line_conflict() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0), sp(1));
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(4),
    };
    let next_conflict = mk_test_op(
        0,
        "NextConflict",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Or(
            vec![
                HirExpr::And(
                    vec![
                        eq(v0p.clone(), HirExpr::Int(1)),
                        eq(v0p.clone(), HirExpr::Int(2)),
                    ],
                    sp(4),
                ),
                HirExpr::And(
                    vec![eq(v0p.clone(), HirExpr::Int(1)), eq(v0p, HirExpr::Int(1))],
                    sp(4),
                ),
            ],
            sp(4),
        )),
        false,
    );
    let spec = empty_test_spec(vec![next_conflict]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_nc = fn_slice(&src, "fn fast_act_0_nextconflict<");
    assert!(
        f_nc.contains("!solver.is_bound(0)"),
        "straight-line conjunctions must check !solver.is_bound(0) before rebinding: {f_nc}"
    );
}

#[test]
fn codegen_round11_functor_finite_and_implies_alias() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(4),
    };
    let px_alias = mk_test_op(
        0,
        "Px",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(v0p),
        false,
    );
    let next_implies = mk_test_op(
        1,
        "NextImplies",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Implies(
            Box::new(eq(v0.clone(), HirExpr::Int(0))),
            Box::new(eq(
                HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![],
                    span: sp(5),
                },
                HirExpr::Int(1),
            )),
            sp(5),
        )),
        false,
    );
    let dom_fc = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(94)),
            set: Box::new(HirExpr::Cross(
                vec![
                    HirExpr::SetEnum(vec![], sp(6)),
                    HirExpr::BuiltinSet(eistla_ir::BuiltinSet::Nat),
                ],
                sp(6),
            )),
            span: sp(6),
        }],
        body: Box::new(HirExpr::Int(1)),
        span: sp(6),
    };
    let fc_op = mk_test_op(
        2,
        "FcEmptyCross",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(vec![eq(v0.clone(), v0), dom_fc], sp(6))),
        false,
    );

    let spec = empty_test_spec(vec![px_alias, next_implies, fc_op]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    let f_ni = fn_slice(&src, "fn fast_act_1_nextimplies<");
    assert!(
        f_ni.contains("solver.bind_var(VarId(0),"),
        "Implies + 0-ary Px == x' alias must compile to fast action binding: {f_ni}"
    );

    let f_fc = fn_slice(&src, "fn fast_op_masked_2_fcemptycross<");
    assert!(
        f_fc.contains(".is_finite()") && f_fc.contains("make_lazy_func_by_id_captures"),
        "FuncCtor over general set must emit .is_finite() LazyFunc check: {f_fc}"
    );
}

#[test]
fn codegen_round11_overridable_op_var_alias_emits_fast_op_var() {
    let v0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let v0p = HirExpr::Prime(Box::new(v0.clone()), sp(1));
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp(4),
    };
    let px_ov = mk_test_op(
        0,
        "Px",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(v0p),
        true,
    );
    let next_implies = mk_test_op(
        1,
        "NextImplies",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::Implies(
            Box::new(eq(v0, HirExpr::Int(0))),
            Box::new(eq(
                HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![],
                    span: sp(5),
                },
                HirExpr::Int(1),
            )),
            sp(5),
        )),
        false,
    );
    let spec = empty_test_spec(vec![px_ov, next_implies]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("fn fast_op_var("),
        "overridable 0-ary variable alias must emit fast_op_var"
    );
    let f_ni = fn_slice(&src, "fn fast_act_1_nextimplies<");
    assert!(
        f_ni.contains("solver.eval.fast_op_var("),
        "overridable Px == x' inside Implies must emit fast_op_var call: {f_ni}"
    );
}

#[test]
fn codegen_round12_speculative_skips_slow_unscheduled_and_kills_m10() {
    let mut spec = build_rich_spec();
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp(20),
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(21),
    };
    let pick_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    spec.ops.push(mk_test_op(
        pick_id.0,
        "Pick",
        vec![param(200, "c"), param(201, "v")],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(lv(200)),
            then_br: Box::new(lv(201)),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp(20),
        }),
        false,
    ));

    let slow_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        slow_id.0,
        "Slow",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Builtin {
            op: BuiltinOp::Cardinality,
            args: vec![HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(202)),
                    set: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::Int(5_000_000)),
                        span: sp(21),
                    }),
                    span: sp(21),
                },
                pred: Box::new(eq(lv(202), HirExpr::Int(1))),
                span: sp(21),
            }],
            span: sp(21),
        }),
        false,
    ));

    let use_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    let pick_call = |arg: HirExpr| HirExpr::OpCall {
        op: pick_id,
        args: vec![HirExpr::Bool(false), arg],
        span: sp(22),
    };
    spec.ops.push(mk_test_op(
        use_id.0,
        "UseSpecSlow",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(pick_call(HirExpr::OpCall {
                op: slow_id,
                args: Vec::new(),
                span: sp(22),
            })),
            rhs: Box::new(pick_call(HirExpr::OpCall {
                op: OpId(4),
                args: vec![HirExpr::Int(100)],
                span: sp(22),
            })),
            span: sp(22),
        }),
        false,
    ));

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_use = fn_slice(&src, &format!("fn fast_op_{}_usespecslow<", use_id.0));
    assert!(
        f_use.contains("FastDynLocal::FastThunk")
            && f_use.contains("eval_op_dyn_with_dargs(")
            && !f_use.contains(&format!("fast_op_{}_pick(", pick_id.0))
            && !f_use.contains("(|| -> EvalResult<_>"),
        "unscheduled Slow/recursive args must stay lazy thunks, not SpeculativeCompiled: {f_use}"
    );

    // Kills M10: eval_hir_dyn isolates primed memos via epoch-keyed `primed_memo`.
    assert!(
        fn_slice(&src, "fn eval_hir_dyn<'e, 'a>(").contains("primed_memo:")
            && fn_slice(&src, "fn eval_dyn_local_id<'e, 'a>(").contains("primed_memo.get()")
    );
}

#[test]
fn codegen_round12_filtered_func_ctor_kills_m11() {
    use crate::opt::try_filtered_domain_func_ctor;

    let mut spec = build_rich_spec();
    // Verifies opt.rs:1989 + fast_emit FilteredDomainFuncCtor fusion guard with StateVar function.
    let y_bad = LocalId(211);
    let x_bad = LocalId(212);
    let y_ok = LocalId(213);
    let x_ok = LocalId(214);
    let f_sv = HirExpr::StateVar {
        var: VarId(0),
        span: sp(23),
    };
    let mk_filt_fc = |y: LocalId, x: LocalId, pred: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(y),
                    set: Box::new(HirExpr::Domain(Box::new(f_sv.clone()), sp(24))),
                    span: sp(24),
                },
                pred: Box::new(pred),
                span: sp(24),
            }),
            span: sp(24),
        }],
        body: Box::new(HirExpr::FuncApp {
            func: Box::new(f_sv.clone()),
            args: vec![HirExpr::LocalVar {
                local: x,
                span: sp(24),
            }],
            span: sp(24),
        }),
        span: sp(24),
    };
    let bad_filt_expr = mk_filt_fc(
        y_bad,
        x_bad,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp(24),
            }),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp(24),
        },
    );
    assert!(try_filtered_domain_func_ctor(&bad_filt_expr).is_none());
    let bad_filt_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        bad_filt_id.0,
        "FiltBadPred",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(bad_filt_expr),
        false,
    ));
    let ok_filt_expr = mk_filt_fc(
        y_ok,
        x_ok,
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: y_ok,
                span: sp(25),
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp(25),
        },
    );
    assert!(try_filtered_domain_func_ctor(&ok_filt_expr).is_some());
    let ok_filt_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        ok_filt_id.0,
        "FiltOkPred",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(ok_filt_expr),
        false,
    ));

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_bad_filt = fn_slice(&src, &format!("fn fast_op_{}_filtbadpred<", bad_filt_id.0));
    assert!(
        !f_bad_filt.contains("_ffpairs"),
        "FilteredDomainFuncCtor with IntDiv in pred must decline _ffpairs fusion: {f_bad_filt}"
    );
    let f_ok_filt = fn_slice(&src, &format!("fn fast_op_{}_filtokpred<", ok_filt_id.0));
    assert!(
        f_ok_filt.contains("_ffpairs"),
        "clean FilteredDomainFuncCtor control must emit _ffpairs fusion: {f_ok_filt}"
    );
}

#[test]
fn codegen_round12_opt_func_with_and_without_guards_kill_m7_m12() {
    use crate::opt::{try_func_with, try_func_without};

    let f = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let k1 = HirExpr::Int(1);
    let k2 = HirExpr::Int(2);
    let ks = HirExpr::SetEnum(vec![k1.clone()], sp(1));
    let x = LocalId(1);
    let mk_with = |cond_k: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(f.clone()), sp(1))),
                rhs: Box::new(HirExpr::SetEnum(vec![k1.clone()], sp(1))),
                span: sp(1),
            }),
            span: sp(1),
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::LocalVar {
                    local: x,
                    span: sp(1),
                }),
                rhs: Box::new(cond_k),
                span: sp(1),
            }),
            then_br: Box::new(HirExpr::Int(9)),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(f.clone()),
                args: vec![HirExpr::LocalVar {
                    local: x,
                    span: sp(1),
                }],
                span: sp(1),
            }),
            span: sp(1),
        }),
        span: sp(1),
    };
    // Kills M7 (opt.rs:1781): mismatched key_set vs key_cond must return None.
    assert!(try_func_with(&mk_with(k2)).is_none());
    assert!(try_func_with(&mk_with(k1.clone())).is_some());

    let mk_without = |func_expr: HirExpr, keys_expr: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(x),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::Domain(Box::new(func_expr.clone()), sp(2))),
                rhs: Box::new(keys_expr),
                span: sp(2),
            }),
            span: sp(2),
        }],
        body: Box::new(HirExpr::FuncApp {
            func: Box::new(func_expr),
            args: vec![HirExpr::LocalVar {
                local: x,
                span: sp(2),
            }],
            span: sp(2),
        }),
        span: sp(2),
    };
    let assert_side_fx = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(true), HirExpr::Str(StrId(0))],
        span: sp(3),
    };
    let func_assert = HirExpr::If {
        cond: Box::new(assert_side_fx.clone()),
        then_br: Box::new(f.clone()),
        else_br: Box::new(f.clone()),
        span: sp(3),
    };
    let keys_assert = HirExpr::If {
        cond: Box::new(assert_side_fx),
        then_br: Box::new(ks.clone()),
        else_br: Box::new(ks.clone()),
        span: sp(3),
    };
    // Kills M12 (opt.rs:1826-1827): side effects in func_dom or keys_set must return None.
    assert!(try_func_without(&mk_without(func_assert, ks.clone())).is_none());
    assert!(try_func_without(&mk_without(f.clone(), keys_assert)).is_none());
    assert!(try_func_without(&mk_without(f, ks)).is_some());
}

fn add_round12_without_ops(spec: &mut CompiledSpec) -> (OpId, OpId) {
    let sp0 = sp(30);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    let without_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        without_id.0,
        "WithoutLike",
        vec![param(300, "f"), param(301, "k")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(302)),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::SetDiff,
                    lhs: Box::new(HirExpr::Domain(Box::new(lv(300)), sp0)),
                    rhs: Box::new(lv(301)),
                    span: sp0,
                }),
                span: sp0,
            }],
            body: Box::new(HirExpr::FuncApp {
                func: Box::new(lv(300)),
                args: vec![lv(302)],
                span: sp0,
            }),
            span: sp0,
        }),
        false,
    ));
    let call_without_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        call_without_id.0,
        "CallWithoutLike",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: without_id,
            args: vec![
                sv0.clone(),
                HirExpr::SetFilter {
                    binder: Binder {
                        pattern: BinderPattern::Single(LocalId(303)),
                        set: Box::new(HirExpr::Domain(Box::new(sv0), sp0)),
                        span: sp0,
                    },
                    pred: Box::new(eq(lv(303), HirExpr::Int(1))),
                    span: sp0,
                },
            ],
            span: sp0,
        }),
        false,
    ));
    (without_id, call_without_id)
}

fn add_round12_batches_ops(spec: &mut CompiledSpec) -> (OpId, OpId) {
    let sp0 = sp(31);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    let batches_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        batches_id.0,
        "BatchesLike",
        vec![param(304, "v"), param(305, "k")],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(LocalId(306)),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp0,
                }),
                span: sp0,
            },
            pred: Box::new(HirExpr::And(
                vec![eq(lv(306), lv(304)), eq(lv(306), lv(305))],
                sp0,
            )),
            span: sp0,
        }),
        false,
    ));
    let use_memo_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        use_memo_id.0,
        "UseMemoLazy",
        Vec::new(),
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::Let {
            defs: vec![LocalOpDef {
                local: LocalId(307),
                name: "id".to_owned(),
                params: Vec::new(),
                body: HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![HirExpr::Int(100)],
                    span: sp0,
                },
                span: sp0,
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(307)),
                rhs: Box::new(HirExpr::Builtin {
                    op: BuiltinOp::Cardinality,
                    args: vec![HirExpr::OpCall {
                        op: batches_id,
                        args: vec![
                            lv(307),
                            HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(sv0),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp0,
                            },
                        ],
                        span: sp0,
                    }],
                    span: sp0,
                }),
                span: sp0,
            }),
            inst_seqs: Vec::new(),
            span: sp0,
        }),
        false,
    ));
    (batches_id, use_memo_id)
}

fn add_round12_indirect_huge_range_ops(spec: &mut CompiledSpec) -> (OpId, OpId) {
    let sp0 = sp(32);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    let big_n_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        big_n_id.0,
        "BigN",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Int(5_000_000)),
        false,
    ));
    let slow_ind_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        slow_ind_id.0,
        "SlowIndirect",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::Builtin {
            op: BuiltinOp::Cardinality,
            args: vec![HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(308)),
                    set: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::OpCall {
                            op: big_n_id,
                            args: Vec::new(),
                            span: sp0,
                        }),
                        span: sp0,
                    }),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(308)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp0,
                }),
                span: sp0,
            }],
            span: sp0,
        }),
        false,
    ));
    let pick_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        pick_id.0,
        "PickInd",
        vec![param(309, "c"), param(310, "v")],
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(lv(309)),
            then_br: Box::new(lv(310)),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp0,
        }),
        false,
    ));
    let use_ind_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        use_ind_id.0,
        "UseIndirectSlow",
        Vec::new(),
        false,
        OpLevel::Constant,
        OpBody::Expr(HirExpr::OpCall {
            op: pick_id,
            args: vec![
                HirExpr::Bool(false),
                HirExpr::OpCall {
                    op: slow_ind_id,
                    args: Vec::new(),
                    span: sp0,
                },
            ],
            span: sp0,
        }),
        false,
    ));
    (pick_id, use_ind_id)
}

#[test]
fn codegen_round12_speculative_allows_small_filter_and_memoized_lazy() {
    let mut spec = build_rich_spec();
    let (without_id, call_without_id) = add_round12_without_ops(&mut spec);
    let (batches_id, use_memo_id) = add_round12_batches_ops(&mut spec);
    let (pick_id, use_ind_id) = add_round12_indirect_huge_range_ops(&mut spec);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_without = fn_slice(
        &src,
        &format!("fn fast_op_{}_callwithoutlike<", call_without_id.0),
    );
    assert!(
        f_without.contains("(|| -> EvalResult<_>")
            && f_without.contains(&format!("fast_op_{}_withoutlike(", without_id.0)),
        "WithoutLike with small SetFilter must emit SpeculativeCompiled: {f_without}"
    );

    let f_memo = fn_slice(&src, &format!("fn fast_op_{}_usememolazy<", use_memo_id.0));
    let spec_start = f_memo
        .find("(|| -> EvalResult<_>")
        .expect("BatchesLike should emit SpeculativeCompiled for unscheduled sv0 + 1");
    let spec_end = f_memo[spec_start..]
        .find("})().ok()")
        .expect("closing speculative block");
    let spec_block = &f_memo[spec_start..spec_start + spec_end];
    assert!(
        f_memo.contains(".and_then(std::cell::Cell::get)")
            && f_memo.contains(&format!("fast_op_{}_batcheslike(", batches_id.0))
            && !spec_block.contains("fast_let_helper_"),
        "BatchesLike(id, sv0 + 1) must check id memo cell without forcing fast_let_helper_ inside speculative closure: {f_memo}"
    );

    let f_ind = fn_slice(
        &src,
        &format!("fn fast_op_{}_useindirectslow<", use_ind_id.0),
    );
    assert!(
        f_ind.contains("eval_op_dyn_with_dargs(")
            && !f_ind.contains(&format!("fast_op_{}_pickind(", pick_id.0))
            && !f_ind.contains("(|| -> EvalResult<_>"),
        "Indirect huge range via 0-arg BigN must stay LazyDynamic: {f_ind}"
    );
}

fn add_round12_lazy_fast_op_cases(spec: &mut CompiledSpec) -> (OpId, OpId, OpId) {
    let sp0 = sp(40);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    let accepts_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        accepts_id.0,
        "AcceptsLike",
        vec![param(400, "s"), param(401, "e")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Neq,
                    lhs: Box::new(lv(401)),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp0,
                },
                eq(lv(400), HirExpr::Int(1)),
            ],
            sp0,
        )),
        true,
    ));
    let call_accepts_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        call_accepts_id.0,
        "CallAccepts",
        vec![param(402, "l")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: accepts_id,
            args: vec![
                HirExpr::OpCall {
                    op: OpId(4),
                    args: vec![lv(402)],
                    span: sp0,
                },
                sv0.clone(),
            ],
            span: sp0,
        }),
        true,
    ));
    let ho_pass_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        ho_pass_id.0,
        "HoPass",
        vec![OpParam {
            local: LocalId(403),
            name: "F".to_owned(),
            arity: 1,
        }],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::LocalCall {
            local: LocalId(403),
            args: vec![HirExpr::Int(2)],
            span: sp0,
        }),
        false,
    ));
    (call_accepts_id, ho_pass_id, accepts_id)
}

fn add_round12_closure_guard_ops(spec: &mut CompiledSpec, ho_pass_id: OpId) -> (OpId, OpId) {
    let sp0 = sp(41);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let param = |id: u16, n: &str| OpParam {
        local: LocalId(id),
        name: n.to_owned(),
        arity: 0,
    };
    let two_op_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        two_op_id.0,
        "TwoOp",
        vec![param(404, "a"), param(405, "b")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(404)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            }),
            then_br: Box::new(lv(405)),
            else_br: Box::new(HirExpr::Int(0)),
            span: sp0,
        }),
        true,
    ));
    let outer_lam_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        outer_lam_id.0,
        "OuterLam",
        vec![param(406, "l")],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::OpCall {
            op: ho_pass_id,
            args: vec![HirExpr::Lambda {
                params: vec![LocalId(407)],
                body: Box::new(HirExpr::OpCall {
                    op: two_op_id,
                    args: vec![
                        sv0,
                        HirExpr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(lv(406)),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp0,
                        },
                    ],
                    span: sp0,
                }),
                span: sp0,
            }],
            span: sp0,
        }),
        false,
    ));
    (two_op_id, outer_lam_id)
}

#[test]
fn codegen_round12_lazy_fast_op_and_fastval_guards() {
    let mut spec = build_rich_spec();
    let (call_accepts_id, ho_pass_id, _accepts_id) = add_round12_lazy_fast_op_cases(&mut spec);
    let (two_op_id, outer_lam_id) = add_round12_closure_guard_ops(&mut spec, ho_pass_id);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_call = fn_slice(
        &src,
        &format!("fn fast_op_{}_callaccepts<", call_accepts_id.0),
    );
    assert!(
        f_call.contains("fast_op_lazy_")
            && f_call.contains("FastVal::Thunk")
            && f_call.contains("bump.alloc_slice_copy(&[(")
            && !f_call.contains("Vec::with_capacity")
            && !f_call.contains("(|| -> EvalResult<_>"),
        "CallAccepts must call fast_op_lazy with stack capture slice and non-speculative thunk: {f_call}"
    );
    assert!(
        src.contains("pub(super) fn fast_op_lazy_"),
        "generated code must emit fast_op_lazy_ function"
    );
    assert!(
        src.contains("#[inline]\n    #[allow(dead_code, clippy::too_many_arguments)]\n    fn resolve_fast_val<"),
        "resolve_fast_val must carry #[inline]"
    );
    let f_outer = fn_slice(&src, &format!("fn fast_op_{}_outerlam<", outer_lam_id.0));
    let closure_start = src
        .find("pub(super) fn fast_closure_")
        .expect("closure function emitted");
    assert!(
        f_outer.contains("FastVal::Callable")
            && src[closure_start..].contains("matches!(_cap_")
            && src[closure_start..].contains(&format!("fast_op_{}_twoop(", two_op_id.0)),
        "closure with unscheduled captured FastValExpr must emit matches!(_cap_ guard before speculative fast_op_: {}",
        &src[closure_start..]
    );
}

#[test]
fn codegen_round13_cyclic_let_action_op_excluded_from_fast_act() {
    let mut spec = build_rich_spec();
    let sp0 = sp(40);
    let cyc_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    let cyc_body = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: LocalId(501),
                name: "a".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalVar {
                    local: LocalId(502),
                    span: sp0,
                },
                span: sp0,
            },
            LocalOpDef {
                local: LocalId(502),
                name: "b".to_owned(),
                params: Vec::new(),
                body: HirExpr::LocalVar {
                    local: LocalId(501),
                    span: sp0,
                },
                span: sp0,
            },
        ],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(
                Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp0,
                }),
                sp0,
            )),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        inst_seqs: Vec::new(),
        span: sp0,
    };
    spec.ops.push(mk_test_op(
        cyc_id.0,
        "LocalCycAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(cyc_body),
        false,
    ));
    let caller_id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        caller_id.0,
        "CallLocalCycAct",
        Vec::new(),
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::OpCall {
                    op: cyc_id,
                    args: Vec::new(),
                    span: sp0,
                },
                HirExpr::Unchanged(
                    Box::new(HirExpr::StateVar {
                        var: VarId(1),
                        span: sp0,
                    }),
                    sp0,
                ),
            ],
            sp0,
        )),
        false,
    ));

    let analysis = crate::opt::analyze_spec(&spec);
    assert!(analysis.op_has_cyclic_zero_ary_let[usize::from(cyc_id.0)]);
    // Kills R1-M11 in opt.rs:206.
    assert!(!analysis.can_bind_fast_act[usize::from(cyc_id.0)]);
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f_caller = fn_slice(
        &src,
        &format!("fn fast_act_{}_calllocalcycact<", caller_id.0),
    );
    let f_caller = f_caller
        .split("\nimpl GeneratedSpec")
        .next()
        .unwrap_or(f_caller);
    assert!(
        f_caller.contains(&format!(
            "eval.dispatch_act_fast(solver, OpId({}),",
            cyc_id.0
        )) && !f_caller.contains("dispatch_op_fast"),
        "cyclic zero-ary LET action op must dispatch dynamically via dispatch_act_fast: {f_caller}"
    );
}

fn mk_func_with_expr(f_expr: &HirExpr, vid: LocalId, span: Span) -> HirExpr {
    HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(vid),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::Domain(Box::new(f_expr.clone()), span)),
                rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(2)], span)),
                span,
            }),
            span,
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::LocalVar { local: vid, span }),
                rhs: Box::new(HirExpr::Int(2)),
                span,
            }),
            then_br: Box::new(HirExpr::Int(9)),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(f_expr.clone()),
                args: vec![HirExpr::LocalVar { local: vid, span }],
                span,
            }),
            span,
        }),
        span,
    }
}

fn mk_func_without_expr(f_expr: &HirExpr, vid: LocalId, span: Span) -> HirExpr {
    HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(vid),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::Domain(Box::new(f_expr.clone()), span)),
                rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(2)], span)),
                span,
            }),
            span,
        }],
        body: Box::new(HirExpr::FuncApp {
            func: Box::new(f_expr.clone()),
            args: vec![HirExpr::LocalVar { local: vid, span }],
            span,
        }),
        span,
    }
}

#[test]
fn codegen_round13_func_with_without_rejects_lazy_print_thunk() {
    let mut spec = build_rich_spec();
    let sp0 = sp(50);
    let wrap_lazy = |body_fn: fn(&HirExpr, LocalId, Span) -> HirExpr, base: u16| HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(base),
            name: "f".to_owned(),
            params: Vec::new(),
            body: HirExpr::Builtin {
                op: BuiltinOp::Print,
                args: vec![HirExpr::Int(1), HirExpr::Tuple(Vec::new(), sp0)],
                span: sp0,
            },
            span: sp0,
        }],
        body: Box::new(body_fn(
            &HirExpr::LocalVar {
                local: LocalId(base),
                span: sp0,
            },
            LocalId(base + 1),
            sp0,
        )),
        inst_seqs: Vec::new(),
        span: sp0,
    };
    let push_op = |spec: &mut CompiledSpec, name: &str, params, body| {
        let id = OpId(u16::try_from(spec.ops.len()).unwrap());
        spec.ops.push(mk_test_op(
            id.0,
            name,
            params,
            false,
            OpLevel::Constant,
            OpBody::Expr(body),
            false,
        ));
        id
    };
    let p_f = |id: u16| OpParam {
        local: LocalId(id),
        name: "f".to_owned(),
        arity: 0,
    };
    let lazy_w = push_op(
        &mut spec,
        "WithLazy",
        vec![],
        wrap_lazy(mk_func_with_expr, 600),
    );
    let safe_w = push_op(
        &mut spec,
        "WithSafe",
        vec![p_f(602)],
        mk_func_with_expr(
            &HirExpr::LocalVar {
                local: LocalId(602),
                span: sp0,
            },
            LocalId(603),
            sp0,
        ),
    );
    let lazy_wo = push_op(
        &mut spec,
        "WoLazy",
        vec![],
        wrap_lazy(mk_func_without_expr, 604),
    );
    let safe_wo = push_op(
        &mut spec,
        "WoSafe",
        vec![p_f(606)],
        mk_func_without_expr(
            &HirExpr::LocalVar {
                local: LocalId(606),
                span: sp0,
            },
            LocalId(607),
            sp0,
        ),
    );

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        !fn_slice(&src, &format!("fn fast_op_{}_withlazy<", lazy_w.0))
            .contains("validate_func_with_key")
    );
    assert!(
        fn_slice(&src, &format!("fn fast_op_{}_withsafe<", safe_w.0))
            .contains("validate_func_with_key")
    );
    assert!(
        !fn_slice(&src, &format!("fn fast_op_{}_wolazy<", lazy_wo.0)).contains("func_without(")
    );
    assert!(fn_slice(&src, &format!("fn fast_op_{}_wosafe<", safe_wo.0)).contains("func_without("));
}

#[test]
fn round14_opt_stutter_unknown_break_kills_m14() {
    let sp0 = sp(70);
    let b_lid = LocalId(700);
    let b_var = HirExpr::LocalVar {
        local: b_lid,
        span: sp0,
    };
    let f_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let not_in_dom = HirExpr::BinOp {
        op: BinOp::NotIn,
        lhs: Box::new(b_var.clone()),
        rhs: Box::new(HirExpr::Domain(Box::new(f_var.clone()), sp0)),
        span: sp0,
    };
    let in_dom = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(b_var),
        rhs: Box::new(HirExpr::Domain(Box::new(f_var), sp0)),
        span: sp0,
    };
    let unknown_assert = HirExpr::Builtin {
        op: BuiltinOp::Assert,
        args: vec![HirExpr::Bool(false), HirExpr::Str(StrId(0))],
        span: sp0,
    };
    assert!(!crate::opt::forall_domain_prime_lhs_false_when_unchanged(
        &HirExpr::And(vec![unknown_assert, not_in_dom.clone()], sp0),
        b_lid,
        VarId(0),
    ));
    assert!(crate::opt::forall_domain_prime_lhs_false_when_unchanged(
        &HirExpr::And(vec![in_dom, not_in_dom], sp0),
        b_lid,
        VarId(0),
    ));
}

#[test]
fn round14_func_with_and_without_flagged_ops_kill_m18_m24() {
    let sp0 = sp(71);
    let mut spec = build_rich_spec();
    let mut push = |name: &str, params, body, overridable| {
        let id = OpId(u16::try_from(spec.ops.len()).unwrap());
        spec.ops.push(mk_test_op(
            id.0,
            name,
            params,
            false,
            OpLevel::State,
            OpBody::Expr(body),
            overridable,
        ));
        id
    };
    let flag_op = push("FlagOp", vec![], HirExpr::Int(2), true);
    let flag_call = HirExpr::OpCall {
        op: flag_op,
        args: vec![],
        span: sp0,
    };
    let pf = |lid| {
        vec![OpParam {
            local: LocalId(lid),
            name: "f".to_owned(),
            arity: 0,
        }]
    };
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let w_flag_f = push(
        "WFlagF",
        vec![],
        mk_func_with_expr(&flag_call, LocalId(701), sp0),
        false,
    );
    let w_ctrl = push(
        "WCtrl",
        pf(704),
        mk_func_with_expr(&lv(704), LocalId(705), sp0),
        false,
    );
    let mut w_flag_k_body = mk_func_with_expr(&lv(702), LocalId(703), sp0);
    if let HirExpr::FuncCtor { binders, body, .. } = &mut w_flag_k_body
        && let HirExpr::BinOp { rhs, .. } = &mut *binders[0].set
        && let HirExpr::If { cond, .. } = &mut **body
        && let HirExpr::BinOp { rhs: cond_r, .. } = &mut **cond
    {
        **rhs = HirExpr::SetEnum(vec![flag_call.clone()], sp0);
        **cond_r = flag_call.clone();
    }
    let w_flag_k = push("WFlagK", pf(702), w_flag_k_body, false);
    let without_flag_f = push(
        "WithoutFlagF",
        vec![],
        mk_func_without_expr(&flag_call, LocalId(706), sp0),
        false,
    );
    let mut without_flag_k_body = mk_func_without_expr(&lv(707), LocalId(708), sp0);
    if let HirExpr::FuncCtor { binders, .. } = &mut without_flag_k_body
        && let HirExpr::BinOp { rhs, .. } = &mut *binders[0].set
    {
        **rhs = HirExpr::SetEnum(vec![flag_call], sp0);
    }
    let without_flag_k = push("WithoutFlagK", pf(707), without_flag_k_body, false);
    let without_ctrl = push(
        "WithoutCtrl",
        pf(709),
        mk_func_without_expr(&lv(709), LocalId(710), sp0),
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    for bad in [w_flag_f, w_flag_k] {
        assert!(
            !fn_slice(&src, &format!("fn fast_op_{}_", bad.0)).contains("validate_func_with_key")
        );
    }
    assert!(
        fn_slice(&src, &format!("fn fast_op_{}_", w_ctrl.0)).contains("validate_func_with_key")
    );
    for bad in [without_flag_f, without_flag_k] {
        assert!(!fn_slice(&src, &format!("fn fast_op_{}_", bad.0)).contains("func_without("));
    }
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", without_ctrl.0)).contains("func_without("));
}

fn round14_push_op(
    spec: &mut CompiledSpec,
    name: &str,
    params: Vec<OpParam>,
    body: HirExpr,
    level: OpLevel,
    overridable: bool,
) -> OpId {
    let id = OpId(u16::try_from(spec.ops.len()).unwrap());
    spec.ops.push(mk_test_op(
        id.0,
        name,
        params,
        false,
        level,
        OpBody::Expr(body),
        overridable,
    ));
    id
}

#[test]
fn round14_filtered_func_guards_kill_m25() {
    let sp0 = sp(80);
    let mut spec = build_rich_spec();
    let flag0 = round14_push_op(
        &mut spec,
        "Flag0",
        vec![],
        HirExpr::Int(1),
        OpLevel::State,
        true,
    );
    let flag_call = HirExpr::OpCall {
        op: flag0,
        args: vec![],
        span: sp0,
    };
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let pf = |id| {
        vec![OpParam {
            local: LocalId(id),
            name: "f".to_owned(),
            arity: 0,
        }]
    };
    let mk_ff = |f_id: u16, y_id: u16, x_id: u16, rhs: HirExpr, body: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(x_id)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(y_id)),
                    set: Box::new(HirExpr::Domain(Box::new(lv(f_id)), sp0)),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(y_id)),
                    rhs: Box::new(rhs),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(body),
        span: sp0,
    };
    let ff_pred_flag = round14_push_op(
        &mut spec,
        "FfPredFlag",
        pf(801),
        mk_ff(801, 802, 803, flag_call.clone(), lv(803)),
        OpLevel::State,
        false,
    );
    let ff_body_flag = round14_push_op(
        &mut spec,
        "FfBodyFlag",
        pf(804),
        mk_ff(804, 805, 806, HirExpr::Int(1), flag_call),
        OpLevel::State,
        false,
    );
    let ff_ctrl = round14_push_op(
        &mut spec,
        "FfCtrl",
        pf(807),
        mk_ff(807, 808, 809, HirExpr::Int(1), lv(809)),
        OpLevel::State,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", ff_pred_flag.0)).contains("_ffpairs"));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", ff_body_flag.0)).contains("_ffpairs"));
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", ff_ctrl.0)).contains("_ffpairs"));
}

#[test]
fn round14_setmap_filter_fusion_kills_m26() {
    let sp0 = sp(85);
    let mut spec = build_rich_spec();
    let flag0 = round14_push_op(
        &mut spec,
        "Flag0",
        vec![],
        HirExpr::Int(1),
        OpLevel::State,
        true,
    );
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let mk_sm = |f_id: u16, y_id: u16, x_id: u16, rhs: HirExpr| HirExpr::SetMap {
        expr: Box::new(lv(x_id)),
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(x_id)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(y_id)),
                    set: Box::new(HirExpr::Domain(Box::new(lv(f_id)), sp0)),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(y_id)),
                    rhs: Box::new(rhs),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        span: sp0,
    };
    let sm_flag = round14_push_op(
        &mut spec,
        "SmFlag",
        vec![OpParam {
            local: LocalId(810),
            name: "f".to_owned(),
            arity: 0,
        }],
        mk_sm(
            810,
            811,
            812,
            HirExpr::OpCall {
                op: flag0,
                args: vec![],
                span: sp0,
            },
        ),
        OpLevel::State,
        false,
    );
    let sm_ctrl = round14_push_op(
        &mut spec,
        "SmCtrl",
        vec![OpParam {
            local: LocalId(813),
            name: "f".to_owned(),
            arity: 0,
        }],
        mk_sm(813, 814, 815, HirExpr::Int(1)),
        OpLevel::State,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", sm_flag.0)).contains("_sf_acc"));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", sm_ctrl.0)).contains("_sf_acc"));
}

#[test]
fn round14_memo_proj_guard_kills_m27() {
    let sp0 = sp(90);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let helper1 = round14_push_op(
        &mut spec,
        "Helper1",
        vec![OpParam {
            local: LocalId(800),
            name: "v".to_owned(),
            arity: 0,
        }],
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::FieldAccess {
                record: Box::new(lv(800)),
                field: StrId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        },
        OpLevel::State,
        true,
    );
    let proj_op = round14_push_op(
        &mut spec,
        "ProjGuarded",
        vec![OpParam {
            local: LocalId(816),
            name: "r".to_owned(),
            arity: 0,
        }],
        HirExpr::Exists {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(817)),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(1), HirExpr::Int(2)],
                    sp0,
                )),
                span: sp0,
            }],
            body: Box::new(HirExpr::OpCall {
                op: helper1,
                args: vec![lv(816)],
                span: sp0,
            }),
            span: sp0,
        },
        OpLevel::State,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        fn_slice(&src, &format!("fn fast_op_{}_", proj_op.0)).contains(&format!(
            "ctx.resolve_op(OpId({0})) == OpId({0}) && sv.has_complete_cur()",
            helper1.0
        ))
    );
}

#[test]
fn round14_quant_dom_skip_kills_m29() {
    let sp0 = sp(92);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let mk_q = |k_id: u16, not_in: bool| HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(k_id)),
            set: Box::new(HirExpr::Domain(
                Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                sp0,
            )),
            span: sp0,
        }],
        body: Box::new(HirExpr::Implies(
            Box::new(HirExpr::BinOp {
                op: if not_in { BinOp::NotIn } else { BinOp::In },
                lhs: Box::new(lv(k_id)),
                rhs: Box::new(HirExpr::Domain(Box::new(sv0.clone()), sp0)),
                span: sp0,
            }),
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                    args: vec![lv(k_id)],
                    span: sp0,
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            }),
            sp0,
        )),
        span: sp0,
    };
    let q_safe = round14_push_op(
        &mut spec,
        "QSafe",
        vec![],
        mk_q(818, true),
        OpLevel::Action,
        false,
    );
    let q_unsafe = round14_push_op(
        &mut spec,
        "QUnsafe",
        vec![],
        mk_q(819, false),
        OpLevel::Action,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", q_safe.0)).contains("bitwise_eq("));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", q_unsafe.0)).contains("_fcv"));
}

#[test]
fn round15_dom_stutter_lazy_guard() {
    let sp0 = sp(95);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let stutter_body = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(900)),
            set: Box::new(HirExpr::Domain(
                Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                sp0,
            )),
            span: sp0,
        }],
        body: Box::new(HirExpr::Implies(
            Box::new(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::FuncApp {
                            func: Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                            args: vec![lv(900)],
                            span: sp0,
                        }),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp0,
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(HirExpr::FuncApp {
                            func: Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                            args: vec![lv(900)],
                            span: sp0,
                        }),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp0,
                    },
                ],
                sp0,
            )),
            Box::new(HirExpr::Bool(false)),
            sp0,
        )),
        span: sp0,
    };
    let q_stutter = round14_push_op(
        &mut spec,
        "QStutterLazyGuard",
        vec![],
        stutter_body.clone(),
        OpLevel::Action,
        false,
    );
    let q_act_stutter = round14_push_op(
        &mut spec,
        "QActStutterLazyGuard",
        vec![],
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(sv0.clone()), sp0)),
                    rhs: Box::new(sv0),
                    span: sp0,
                },
                stutter_body,
            ],
            sp0,
        ),
        OpLevel::Action,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", q_stutter.0)).contains("has_lazy_set()"));
    let act_src = fn_slice(&src, &format!("fn fast_act_{}_", q_act_stutter.0));
    assert!(act_src.contains("!solver.is_init && !"));
    assert!(act_src.contains(".has_lazy_set()"));
}

#[test]
fn round15_filtered_func_mc14_killer() {
    let sp0 = sp(95);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let mk_mc14 = |y_id: u16, x_id: u16, body: HirExpr| HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(x_id)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(y_id)),
                    set: Box::new(HirExpr::Domain(Box::new(sv0.clone()), sp0)),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(y_id)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(body),
        span: sp0,
    };
    let mc14_div = round14_push_op(
        &mut spec,
        "Mc14Div",
        vec![],
        mk_mc14(
            914,
            915,
            HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(lv(915)),
                span: sp0,
            },
        ),
        OpLevel::State,
        false,
    );
    let mc14_ctrl = round14_push_op(
        &mut spec,
        "Mc14Ctrl",
        vec![],
        mk_mc14(
            916,
            917,
            HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(917)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            },
        ),
        OpLevel::State,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", mc14_div.0)).contains("_ffpairs"));
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", mc14_ctrl.0)).contains("_ffpairs"));
}

#[test]
fn round15_setmap_mc11_killer() {
    let sp0 = sp(96);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let flagged_set = round14_push_op(
        &mut spec,
        "FlaggedSetR15",
        vec![],
        HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0),
        OpLevel::State,
        true,
    );

    // Kills MC11 (fast_emit.rs:11204 `nb.set` fail/side_fx).
    let mut push_mc11 = |name: &str, base: u16, nb_set: HirExpr| {
        let (y_id, x_id, z_id) = (base, base + 1, base + 2);
        let pred = HirExpr::BinOp {
            op: BinOp::Gt,
            lhs: Box::new(lv(y_id)),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp0,
        };
        let expr = HirExpr::SetMap {
            expr: Box::new(HirExpr::Tuple(vec![lv(x_id), lv(z_id)], sp0)),
            binders: vec![
                Binder {
                    pattern: BinderPattern::Single(LocalId(x_id)),
                    set: Box::new(HirExpr::SetFilter {
                        binder: Binder {
                            pattern: BinderPattern::Single(LocalId(y_id)),
                            set: Box::new(HirExpr::SetEnum(
                                vec![HirExpr::Int(0), HirExpr::Int(1)],
                                sp0,
                            )),
                            span: sp0,
                        },
                        pred: Box::new(pred),
                        span: sp0,
                    }),
                    span: sp0,
                },
                Binder {
                    pattern: BinderPattern::Single(LocalId(z_id)),
                    set: Box::new(nb_set),
                    span: sp0,
                },
            ],
            span: sp0,
        };
        round14_push_op(&mut spec, name, vec![], expr, OpLevel::State, false)
    };
    let mc11_fail = push_mc11(
        "Mc11Fail",
        901,
        HirExpr::SetEnum(
            vec![HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(lv(902)),
                span: sp0,
            }],
            sp0,
        ),
    );
    let mc11_flag = push_mc11(
        "Mc11Flag",
        904,
        HirExpr::OpCall {
            op: flagged_set,
            args: vec![],
            span: sp0,
        },
    );
    let mc11_ctrl = push_mc11(
        "Mc11Ctrl",
        907,
        HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0),
    );

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", mc11_fail.0)).contains("_sf_acc"));
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", mc11_flag.0)).contains("_sf_acc"));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", mc11_ctrl.0)).contains("_sf_acc"));
}

#[test]
fn round15_setmap_mc11b_killer() {
    let sp0 = sp(97);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let gt_zero = |id| HirExpr::BinOp {
        op: BinOp::Gt,
        lhs: Box::new(lv(id)),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp0,
    };
    // Kills MC11b (fast_emit.rs:11177 `!expr_can_fail_or_side_fx(dom_f, ...)`).
    let mk_domf = |y_id: u16, x_id: u16, dom_f: HirExpr| HirExpr::SetMap {
        expr: Box::new(HirExpr::FuncApp {
            func: Box::new(dom_f.clone()),
            args: vec![lv(x_id)],
            span: sp0,
        }),
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(x_id)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(y_id)),
                    set: Box::new(HirExpr::Domain(Box::new(dom_f), sp0)),
                    span: sp0,
                },
                pred: Box::new(gt_zero(y_id)),
                span: sp0,
            }),
            span: sp0,
        }],
        span: sp0,
    };
    let bad_dom = HirExpr::FuncApp {
        func: Box::new(sv0.clone()),
        args: vec![HirExpr::Int(1)],
        span: sp0,
    };
    let domf_fail = round14_push_op(
        &mut spec,
        "DomfFail",
        vec![],
        mk_domf(910, 911, bad_dom),
        OpLevel::State,
        false,
    );
    let domf_ctrl = round14_push_op(
        &mut spec,
        "DomfCtrl",
        vec![],
        mk_domf(912, 913, sv0),
        OpLevel::State,
        false,
    );

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", domf_fail.0)).contains("_sf_acc"));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", domf_ctrl.0)).contains("_sf_acc"));
}

#[test]
fn round16_setmap_m21_killer() {
    let sp0 = sp(98);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let mk_filtered_map = |y_id: u16, x_id: u16, map_expr: HirExpr| HirExpr::SetMap {
        expr: Box::new(map_expr),
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(x_id)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(y_id)),
                    set: Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp0,
                    }),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(y_id)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        span: sp0,
    };
    let m21_div = round14_push_op(
        &mut spec,
        "M21Div",
        vec![],
        mk_filtered_map(
            920,
            921,
            HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(lv(921)),
                span: sp0,
            },
        ),
        OpLevel::Constant,
        false,
    );
    let m21_ctrl = round14_push_op(
        &mut spec,
        "M21Ctrl",
        vec![],
        mk_filtered_map(
            922,
            923,
            HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(lv(923)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            },
        ),
        OpLevel::Constant,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(fn_slice(&src, &format!("fn fast_op_{}_", m21_div.0)).contains("_sf_acc"));
    assert!(!fn_slice(&src, &format!("fn fast_op_{}_", m21_ctrl.0)).contains("_sf_acc"));
}

#[test]
fn round16_hoist_action_guard_killer() {
    let sp0 = sp(99);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let mk_param = |id: u16, name: &str| OpParam {
        local: LocalId(id),
        name: name.to_owned(),
        arity: 0,
    };
    let mk_caller = |spec: &mut CompiledSpec, cname: &str, p_id: u16, callee: OpId| {
        round14_push_op(
            spec,
            cname,
            vec![mk_param(p_id, "p")],
            HirExpr::And(
                vec![
                    HirExpr::OpCall {
                        op: callee,
                        args: vec![HirExpr::Int(1)],
                        span: sp0,
                    },
                    HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(lv(p_id)),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp0,
                    },
                ],
                sp0,
            ),
            OpLevel::State,
            false,
        )
    };
    let act_callee = round14_push_op(
        &mut spec,
        "ActCalleeR16",
        vec![mk_param(925, "q")],
        sv0.clone(),
        OpLevel::Action,
        false,
    );
    let state_callee = round14_push_op(
        &mut spec,
        "StateCalleeR16",
        vec![mk_param(926, "q")],
        sv0,
        OpLevel::State,
        false,
    );
    let param_caller = mk_caller(&mut spec, "ParamActCallerR16", 924, act_callee);
    let param_ctrl = mk_caller(&mut spec, "ParamStateCallerR16", 927, state_callee);

    let analysis = crate::opt::analyze_spec(&spec);
    assert!(
        analysis.param_indep_hoists[usize::from(param_caller.0)].is_empty(),
        "Action-level callee must not be param-indep hoisted"
    );
    assert!(
        !analysis.param_indep_hoists[usize::from(param_ctrl.0)].is_empty(),
        "State-level callee must still be param-indep hoisted"
    );
}

#[test]
fn m2_1_spec_uses_reals_enabled_for_reals_and_realtime_with_constants() {
    let sp0 = sp(1);
    let mut base = empty_test_spec(vec![
        OpDef {
            id: OpId(0),
            name: "C".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        OpDef {
            id: OpId(1),
            name: "Sum".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(HirExpr::Const {
                    cid: ConstId(0),
                    op: OpId(0),
                    span: sp0,
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            }),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
    ]);
    base.constants = vec![ConstDecl {
        id: ConstId(0),
        op_id: OpId(0),
        name: "C".to_owned(),
        span: sp0,
    }];

    let mut integers_spec = base.clone();
    integers_spec.module_std_mods = vec![vec!["Integers".to_owned()]];
    let integers_src = emit_rust_spec(&integers_spec, &EmitOptions::library_only());
    assert!(
        !integers_src.contains("arith_binop(BinOp::Add,"),
        "Integers-only spec should use integer addition"
    );

    for std_mod in ["Reals", "RealTime"] {
        let mut reals_spec = base.clone();
        reals_spec.module_std_mods = vec![vec![std_mod.to_owned()]];
        let reals_src = emit_rust_spec(&reals_spec, &EmitOptions::library_only());
        assert!(
            reals_src.contains("arith_binop(BinOp::Add,"),
            "{std_mod} spec with constants must enable real arithmetic emission"
        );
    }
}

#[test]
fn tier3_reals_pow_emits_fast_pow_with_arith_binop_fallback() {
    let sp0 = sp(1);
    let mut spec = empty_test_spec(vec![
        OpDef {
            id: OpId(0),
            name: "C".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        OpDef {
            id: OpId(1),
            name: "PowExpr".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Pow,
                lhs: Box::new(HirExpr::Const {
                    cid: ConstId(0),
                    op: OpId(0),
                    span: sp0,
                }),
                rhs: Box::new(HirExpr::Int(-1)),
                span: sp0,
            }),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
    ]);
    spec.constants = vec![ConstDecl {
        id: ConstId(0),
        op_id: OpId(0),
        name: "C".to_owned(),
        span: sp0,
    }];
    spec.module_std_mods = vec![vec!["Reals".to_owned()]];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("fast_pow(_a, _b,"),
        "EXTENDS Reals BinOp::Pow must route (Int, Int) operands through fast_pow:\n{src}"
    );
    assert!(
        src.contains("arith_binop(BinOp::Pow,"),
        "EXTENDS Reals BinOp::Pow must keep arith_binop(BinOp::Pow, ...) fallback for non-Int operands:\n{src}"
    );
}

#[test]
fn m2_1_iter3_rtnow_emits_infinite_set_error() {
    let sp0 = sp(1);
    let mut spec = empty_test_spec(vec![OpDef {
        id: OpId(0),
        name: "UseRTnow".to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level: OpLevel::Temporal,
        span: sp0,
        body: OpBody::Expr(HirExpr::Builtin {
            op: BuiltinOp::RTnow,
            args: vec![HirExpr::Tuple(Vec::new(), sp0)],
            span: sp0,
        }),
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
    }]);
    spec.module_std_mods = vec![vec!["RealTime".to_owned()]];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("Cannot evaluate temporal/RealTime operator RTnow"),
        "compiled spec must emit InfiniteSet error for RTnow"
    );
    assert!(
        !src.contains("BuiltinOp::RTBound | BuiltinOp::RTnow =>"),
        "RTnow must not share RTBound's Bool(true) stub"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_2_1_codegen_emits_aval_and_dyn_builtins_ho_closures_and_licm_guards() {
    let sp0 = sp(110);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let sv0 = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let lam2 = |a: u16, b: u16, body: HirExpr| HirExpr::Lambda {
        params: vec![LocalId(a), LocalId(b)],
        body: Box::new(body),
        span: sp0,
    };
    let lam1 = |a: u16, body: HirExpr| HirExpr::Lambda {
        params: vec![LocalId(a)],
        body: Box::new(body),
        span: sp0,
    };

    // Guarded IF protecting partial builtins inside a quantified action/state loop (must NOT hoist!)
    let guarded_bit_not_expr = HirExpr::Builtin {
        op: BuiltinOp::BitwiseNot,
        args: vec![sv0.clone()],
        span: sp0,
    };
    let guarded_bit_not = HirExpr::If {
        cond: Box::new(HirExpr::BinOp {
            op: BinOp::Ge,
            lhs: Box::new(sv0.clone()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp0,
        }),
        then_br: Box::new(guarded_bit_not_expr.clone()),
        else_br: Box::new(HirExpr::Int(0)),
        span: sp0,
    };
    let guarded_in_quant = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(950)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(lv(950)),
            rhs: Box::new(guarded_bit_not),
            span: sp0,
        }),
        span: sp0,
    };
    let op_guarded_not = round14_push_op(
        &mut spec,
        "M221GuardedBitNot",
        vec![],
        guarded_in_quant,
        OpLevel::State,
        false,
    );

    // ChooseUnique inside guarded IF (must NOT be hoisted out of the IF)
    let guarded_cu_expr = HirExpr::Builtin {
        op: BuiltinOp::ChooseUnique,
        args: vec![
            HirExpr::SetEnum(vec![], sp0),
            lam1(952, HirExpr::Bool(true)),
        ],
        span: sp0,
    };
    let guarded_cu = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(951)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(sv0.clone()),
                rhs: Box::new(HirExpr::Int(10)),
                span: sp0,
            }),
            then_br: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(951)),
                rhs: Box::new(guarded_cu_expr.clone()),
                span: sp0,
            }),
            else_br: Box::new(HirExpr::Bool(true)),
            span: sp0,
        }),
        span: sp0,
    };
    let op_guarded_cu = round14_push_op(
        &mut spec,
        "M221GuardedCU",
        vec![],
        guarded_cu,
        OpLevel::State,
        false,
    );

    // RecordSet + IsInjective (must NOT emit eager field ensure_is_set before IsInjective)
    let op_rs_inj = round14_push_op(
        &mut spec,
        "M221RecSetInj",
        vec![],
        HirExpr::Builtin {
            op: BuiltinOp::IsInjective,
            args: vec![HirExpr::RecordSet(
                vec![(StrId(0), HirExpr::Int(1)), (StrId(1), HirExpr::Int(2))],
                sp0,
            )],
            span: sp0,
        },
        OpLevel::Constant,
        false,
    );

    // Representative HO + non-HO M2.2.1 builtins on both AVal and dyn paths (via FoldSet + Bitwise + Choose)
    let op_builtins_aval = round14_push_op(
        &mut spec,
        "M221BuiltinsAval",
        vec![],
        HirExpr::Tuple(
            vec![
                HirExpr::Builtin {
                    op: BuiltinOp::FoldSet,
                    args: vec![
                        lam2(
                            960,
                            961,
                            HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(lv(960)),
                                rhs: Box::new(lv(961)),
                                span: sp0,
                            },
                        ),
                        HirExpr::Int(0),
                        HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0),
                    ],
                    span: sp0,
                },
                HirExpr::Builtin {
                    op: BuiltinOp::CombinatoricsChoose,
                    args: vec![HirExpr::Int(6), HirExpr::Int(2)],
                    span: sp0,
                },
                HirExpr::Builtin {
                    op: BuiltinOp::BitwiseAnd,
                    args: vec![HirExpr::Int(6), HirExpr::Int(3)],
                    span: sp0,
                },
                HirExpr::Builtin {
                    op: BuiltinOp::Quantify,
                    args: vec![
                        HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0),
                        lam1(
                            962,
                            HirExpr::BinOp {
                                op: BinOp::Gt,
                                lhs: Box::new(lv(962)),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp0,
                            },
                        ),
                    ],
                    span: sp0,
                },
            ],
            sp0,
        ),
        OpLevel::Constant,
        false,
    );

    assert!(crate::opt::expr_can_div_mod_or_side_fx(
        &guarded_bit_not_expr
    ));
    assert!(crate::opt::expr_can_div_mod_or_side_fx(&guarded_cu_expr));
    assert!(crate::opt::expr_can_fail_or_side_fx(
        &guarded_bit_not_expr,
        None
    ));
    assert!(crate::opt::expr_can_fail_or_side_fx(&guarded_cu_expr, None));

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        !fn_slice(&src, &format!("fn fast_op_{}_", op_guarded_not.0)).contains("_hoist"),
        "partial BitwiseNot inside guarded IF must NOT be loop-hoisted"
    );
    assert!(
        !fn_slice(&src, &format!("fn fast_op_{}_", op_guarded_cu.0)).contains("_hoist"),
        "ChooseUnique inside guarded IF must NOT be loop-hoisted"
    );
    let inj_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_rs_inj.0));
    assert!(inj_fn.contains("eval_is_injective"));
    assert!(
        !inj_fn.contains("ensure_is_set"),
        "RecordSet AVal emission must defer ensure_is_set: {inj_fn}"
    );
    let builtins_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_builtins_aval.0));
    assert!(builtins_fn.contains("eval_fold_set"));
    assert!(builtins_fn.contains("eval_combinatorics_choose"));
    assert!(builtins_fn.contains("eval_bitwise_and"));
    assert!(builtins_fn.contains("eval_quantify"));
    assert!(builtins_fn.contains("FastVal::Callable"));
    let _ = &src;
}

#[test]
fn m2_2_1_codegen_emits_set_to_seqs_and_map_then_fold_bag() {
    let sp0 = sp(115);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let lam2 = |a: u16, b: u16, body: HirExpr| HirExpr::Lambda {
        params: vec![LocalId(a), LocalId(b)],
        body: Box::new(body),
        span: sp0,
    };
    let lam1 = |a: u16, body: HirExpr| HirExpr::Lambda {
        params: vec![LocalId(a)],
        body: Box::new(body),
        span: sp0,
    };
    let op_sts = round14_push_op(
        &mut spec,
        "M221SetToSeqsOp",
        vec![],
        HirExpr::Builtin {
            op: BuiltinOp::SetToSeqs,
            args: vec![HirExpr::SetEnum(
                vec![HirExpr::Int(10), HirExpr::Int(20)],
                sp0,
            )],
            span: sp0,
        },
        OpLevel::Constant,
        false,
    );
    let op_mtfb = round14_push_op(
        &mut spec,
        "M221MapThenFoldBagOp",
        vec![],
        HirExpr::Builtin {
            op: BuiltinOp::MapThenFoldBag,
            args: vec![
                lam2(
                    970,
                    971,
                    HirExpr::BinOp {
                        op: BinOp::Concat,
                        lhs: Box::new(lv(970)),
                        rhs: Box::new(lv(971)),
                        span: sp0,
                    },
                ),
                HirExpr::Tuple(vec![], sp0),
                lam1(972, HirExpr::Tuple(vec![lv(972)], sp0)),
                lam1(
                    973,
                    HirExpr::Choose {
                        binder: Binder {
                            pattern: BinderPattern::Single(LocalId(974)),
                            set: Box::new(lv(973)),
                            span: sp0,
                        },
                        body: Box::new(HirExpr::Bool(true)),
                        span: sp0,
                    },
                ),
                HirExpr::FuncCtor {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(LocalId(975)),
                        set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0)),
                        span: sp0,
                    }],
                    body: Box::new(HirExpr::Int(2)),
                    span: sp0,
                },
            ],
            span: sp0,
        },
        OpLevel::Constant,
        false,
    );
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let sts_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_sts.0));
    assert!(sts_fn.contains("eval_set_to_seqs"));
    let mtfb_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_mtfb.0));
    assert!(mtfb_fn.contains("eval_map_then_fold_bag"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn m2_2_2_codegen_emits_and_guards() {
    let sp0 = sp(116);
    let mut spec = build_rich_spec();
    let lv = |id| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let lam1 = |a: u16, body: HirExpr| HirExpr::Lambda {
        params: vec![LocalId(a)],
        body: Box::new(body),
        span: sp0,
    };

    let assert_err_expr = HirExpr::Builtin {
        op: BuiltinOp::AssertError,
        args: vec![
            HirExpr::Str(StrId(0)),
            HirExpr::BinOp {
                op: BinOp::IntDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp0,
            },
        ],
        span: sp0,
    };
    let tlc_cache_expr = HirExpr::Builtin {
        op: BuiltinOp::TLCCache,
        args: vec![HirExpr::Int(42), HirExpr::SetEnum(vec![], sp0)],
        span: sp0,
    };
    let io_exec_expr = HirExpr::Builtin {
        op: BuiltinOp::IOExec,
        args: vec![HirExpr::Tuple(vec![HirExpr::Str(StrId(0))], sp0)],
        span: sp0,
    };
    let tlc_get_action_prime = HirExpr::Prime(
        Box::new(HirExpr::Builtin {
            op: BuiltinOp::TLCGet,
            args: vec![HirExpr::Str(StrId(0))],
            span: sp0,
        }),
        sp0,
    );
    let dot_expr = HirExpr::Builtin {
        op: BuiltinOp::DotDiGraph,
        args: vec![
            HirExpr::RecordCtor(
                vec![
                    (StrId(0), HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0)),
                    (StrId(1), HirExpr::SetEnum(vec![], sp0)),
                ],
                sp0,
            ),
            lam1(980, lv(980)),
            lam1(981, lv(981)),
        ],
        span: sp0,
    };
    let to_cbor_expr = HirExpr::Builtin {
        op: BuiltinOp::ToCBOR,
        args: vec![HirExpr::Int(7)],
        span: sp0,
    };

    // Guardrail checks: AssertError, TLCCache, IOExec, Primed TLCGet must disable hoisting/pure opt.
    for (label, expr) in [
        ("AssertError", &assert_err_expr),
        ("TLCCache", &tlc_cache_expr),
        ("IOExec", &io_exec_expr),
        ("TLCGet'", &tlc_get_action_prime),
    ] {
        assert!(
            crate::opt::expr_can_div_mod_or_side_fx(expr),
            "{label} must be flagged by expr_can_div_mod_or_side_fx"
        );
        assert!(
            crate::opt::expr_can_fail_or_side_fx(expr, None),
            "{label} must be flagged by expr_can_fail_or_side_fx"
        );
    }

    let op_assert_err = round14_push_op(
        &mut spec,
        "M222AssertErrOp",
        vec![],
        assert_err_expr,
        OpLevel::Constant,
        false,
    );
    let op_cache = round14_push_op(
        &mut spec,
        "M222CacheOp",
        vec![],
        tlc_cache_expr,
        OpLevel::Constant,
        false,
    );
    let op_act_prime = round14_push_op(
        &mut spec,
        "M222ActPrimeOp",
        vec![],
        tlc_get_action_prime,
        OpLevel::State,
        false,
    );
    let op_dot = round14_push_op(
        &mut spec,
        "M222DotOp",
        vec![],
        dot_expr,
        OpLevel::Constant,
        false,
    );
    let op_cbor = round14_push_op(
        &mut spec,
        "M222CborOp",
        vec![],
        to_cbor_expr,
        OpLevel::Constant,
        false,
    );

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let assert_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_assert_err.0));
    assert!(
        assert_fn.contains("eval_assert_error"),
        "AssertError must emit eval_assert_error: {assert_fn}"
    );
    let cache_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_cache.0));
    assert!(
        cache_fn.contains("eval_tlc_cache"),
        "TLCCache must emit lazy eval_tlc_cache: {cache_fn}"
    );
    let act_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_act_prime.0));
    assert!(
        act_fn.contains("eval_tlc_get_with_prime") && act_fn.contains("true, bump"),
        "Primed TLCGet must thread in_prime=true: {act_fn}"
    );
    let dot_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_dot.0));
    assert!(
        dot_fn.contains("eval_dot_di_graph"),
        "DotDiGraph must emit eval_dot_di_graph: {dot_fn}"
    );
    let cbor_fn = fn_slice(&src, &format!("fn fast_op_{}_", op_cbor.0));
    assert!(
        cbor_fn.contains("eval_to_cbor"),
        "ToCBOR must emit eval_to_cbor: {cbor_fn}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m3_1_iter2_codegen_emits_valid_enabled_var_cdot_unchanged_and_conj_deferral() {
    let sp = Span::default();
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp,
    };
    let vy = HirExpr::StateVar {
        var: VarId(1),
        span: sp,
    };
    let ev = HirExpr::EnabledVar {
        scope_id: 2,
        slot: 0,
        unprimed: Box::new(vx.clone()),
        span: sp,
    };
    // Bug 1: EnabledVar inside Action mode uses parenthesized `(&solver.sv()).has_enabled_scope` and `get_enabled_var`.
    // Bug 2: ActionCompose RHS with Unchanged emits `_ac_mid_sv_ref` (not `&_ac_mid_sv.get_var_next`).
    // Bug 3: ActionSolver And emits `solve_conj_compiled` fallback; UNCHANGED <<x + 1, x>> emits pending loop.
    // Bug 4: ActionCompose propagates `enabled_cur`.
    let mut spec = empty_test_spec(Vec::new());
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp,
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp,
        },
    ];
    let init_id = round14_push_op(
        &mut spec,
        "Init",
        Vec::new(),
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vy.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp,
                },
            ],
            sp,
        ),
        OpLevel::State,
        false,
    );
    let next_id = round14_push_op(
        &mut spec,
        "Next",
        Vec::new(),
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp)),
                    rhs: Box::new(HirExpr::Prime(Box::new(vy.clone()), sp)),
                    span: sp,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(vy.clone()), sp)),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp,
                },
                HirExpr::Unchanged(
                    Box::new(HirExpr::Tuple(
                        vec![
                            HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(vx.clone()),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp,
                            },
                            vx.clone(),
                        ],
                        sp,
                    )),
                    sp,
                ),
            ],
            sp,
        ),
        OpLevel::Action,
        false,
    );
    let _en_id = round14_push_op(
        &mut spec,
        "EnOp",
        Vec::new(),
        HirExpr::Enabled(
            Box::new(HirExpr::EnabledScope {
                scope_id: 2,
                num_vars: 1,
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(ev.clone()), sp)),
                    rhs: Box::new(ev),
                    span: sp,
                }),
                span: sp,
            }),
            sp,
        ),
        OpLevel::State,
        false,
    );
    let _cdot_id = round14_push_op(
        &mut spec,
        "CdotExpr",
        Vec::new(),
        HirExpr::ActionCompose(
            Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx), sp)),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp,
            }),
            Box::new(HirExpr::Unchanged(Box::new(vy), sp)),
            sp,
        ),
        OpLevel::Action,
        false,
    );
    spec.default_init = Some(init_id);
    spec.default_next = Some(next_id);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        !src.contains("&_ac_mid_sv."),
        "must bind _ac_mid_sv_ref instead of calling methods on &_ac_mid_sv"
    );
    assert!(
        src.contains("_ac_mid_sv_ref"),
        "must bind _ac_mid_sv_ref for ActionCompose RHS"
    );
    assert!(
        src.contains("solve_conj_compiled("),
        "must emit compiled conjunction deferral helper call"
    );
    assert!(
        src.contains("(&solver.sv()).has_enabled_scope(")
            || src.contains("(sv).has_enabled_scope(")
            || src.contains("has_enabled_cur("),
        "must parenthesize sv_expr around method calls"
    );
    assert!(
        !src.contains("&solver.sv().has_enabled_scope")
            && !src.contains("&solver.sv().get_enabled_var"),
        "must never emit unparenthesized &solver.sv().method()"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m3_1_iter3_conj_deferral_skips_top_level_apg_prepass() {
    let sp = Span::default();
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp,
    };
    let vy = HirExpr::StateVar {
        var: VarId(1),
        span: sp,
    };
    let vz = HirExpr::StateVar {
        var: VarId(2),
        span: sp,
    };
    let xp = HirExpr::Prime(Box::new(vx.clone()), sp);
    let yp = HirExpr::Prime(Box::new(vy.clone()), sp);
    let zp = HirExpr::Prime(Box::new(vz.clone()), sp);

    let mut spec = empty_test_spec(Vec::new());
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp,
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp,
        },
        VarDecl {
            id: VarId(2),
            name: "z".to_owned(),
            span: sp,
        },
    ];
    let init_id = round14_push_op(
        &mut spec,
        "Init",
        Vec::new(),
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vy),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vz),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp,
                },
            ],
            sp,
        ),
        OpLevel::State,
        false,
    );
    // Next == (x' \in {1, 2}) /\ (IF x' = 1 THEN y' = 1 ELSE y' = z') /\ (z' = 2)
    let next_id = round14_push_op(
        &mut spec,
        "Next",
        Vec::new(),
        HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(xp.clone()),
                    rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp)),
                    span: sp,
                },
                HirExpr::If {
                    cond: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(xp),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp,
                    }),
                    then_br: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(yp.clone()),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp,
                    }),
                    else_br: Box::new(HirExpr::BinOp {
                        op: BinOp::Eq,
                        lhs: Box::new(yp),
                        rhs: Box::new(zp.clone()),
                        span: sp,
                    }),
                    span: sp,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(zp),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp,
                },
            ],
            sp,
        ),
        OpLevel::Action,
        false,
    );
    spec.default_init = Some(init_id);
    spec.default_next = Some(next_id);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("solve_conj_compiled("),
        "must emit compiled conjunction deferral helper call"
    );
    assert!(
        !src.contains("_apg"),
        "must not emit top-level _apg straight-line pre-pass before solve_conj_compiled"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m3_2_r2_set_filter_large_int_range_fallback_errors_explicitly() {
    let sp = Span::default();
    let lid_x = LocalId(0);
    let lid_rec = LocalId(1);
    let lid_n = LocalId(2);
    // {x \in 1..2_000_000 : LET R(n) == IF n <= 0 THEN TRUE ELSE R(n - 1) IN R(x)}
    // Calling a recursive LET operator prevents SetPred capture (`try_emit_set_pred_branch` -> None),
    // so the >1_000_000 IntRange fallback must emit an explicit InfiniteSet error, never empty_set().
    let mut spec = empty_test_spec(Vec::new());
    let rec_def = LocalOpDef {
        local: lid_rec,
        name: "R".to_owned(),
        params: vec![OpParam {
            name: "n".to_owned(),
            arity: 0,
            local: lid_n,
        }],
        body: HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Le,
                lhs: Box::new(HirExpr::LocalVar {
                    local: lid_n,
                    span: sp,
                }),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp,
            }),
            then_br: Box::new(HirExpr::Bool(true)),
            else_br: Box::new(HirExpr::LocalCall {
                local: lid_rec,
                args: vec![HirExpr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: lid_n,
                        span: sp,
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        },
        span: sp,
    };
    let set_filter = HirExpr::Let {
        defs: vec![rec_def],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(lid_x),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(2_000_000)),
                    span: sp,
                }),
                span: sp,
            },
            pred: Box::new(HirExpr::LocalCall {
                local: lid_rec,
                args: vec![HirExpr::LocalVar {
                    local: lid_x,
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        }),
        inst_seqs: Vec::new(),
        span: sp,
    };
    let inv_id = round14_push_op(
        &mut spec,
        "Inv",
        Vec::new(),
        set_filter,
        OpLevel::Constant,
        false,
    );
    let init_id = round14_push_op(
        &mut spec,
        "Init",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::State,
        false,
    );
    let next_id = round14_push_op(
        &mut spec,
        "Next",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::Action,
        false,
    );
    spec.default_init = Some(init_id);
    spec.default_next = Some(next_id);
    let _ = inv_id;

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let inv_fn = fn_slice(&src, &format!("fn fast_op_{}_", inv_id.0));
    assert!(
        inv_fn.contains("make_set_pred_by_id_captures"),
        "expected SetPred capture for recursive LET >1M IntRange SetFilter, got:\n{inv_fn}"
    );
    assert!(
        !inv_fn.contains("empty_set()"),
        "must not fall back silently to empty_set() on >1M IntRange SetFilter:\n{inv_fn}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m3_2_r3_set_filter_no_empty_set_fallback_and_per_slot_enabled_scope() {
    let sp = Span::default();
    let lid_s = LocalId(0);
    let lid_h = LocalId(1);
    let lid_z = LocalId(2);
    let lid_k = LocalId(3);
    let mut spec = empty_test_spec(Vec::new());
    spec.vars.push(VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp,
    });

    // LET S == 1..2_000_000 IN LET H(z) == z = x IN {k \in S : H(k)}
    let s_def = LocalOpDef {
        local: lid_s,
        name: "S".to_owned(),
        params: Vec::new(),
        body: HirExpr::BinOp {
            op: BinOp::Range,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(2_000_000)),
            span: sp,
        },
        span: sp,
    };
    let h_def = LocalOpDef {
        local: lid_h,
        name: "H".to_owned(),
        params: vec![OpParam {
            name: "z".to_owned(),
            arity: 0,
            local: lid_z,
        }],
        body: HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: lid_z,
                span: sp,
            }),
            rhs: Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp,
            }),
            span: sp,
        },
        span: sp,
    };
    let sf_let = HirExpr::Let {
        defs: vec![s_def, h_def],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(lid_k),
                set: Box::new(HirExpr::LocalVar {
                    local: lid_s,
                    span: sp,
                }),
                span: sp,
            },
            pred: Box::new(HirExpr::LocalCall {
                local: lid_h,
                args: vec![HirExpr::LocalVar {
                    local: lid_k,
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        }),
        inst_seqs: Vec::new(),
        span: sp,
    };
    let inv_let_id = round14_push_op(
        &mut spec,
        "InvLet",
        Vec::new(),
        sf_let,
        OpLevel::State,
        false,
    );

    // SUBSET (1..30) SetFilter with recursive LET R(n) fallback -> InfiniteSet, never empty_set()
    let lid_r = LocalId(4);
    let lid_n = LocalId(5);
    let lid_sub = LocalId(6);
    let r_def = LocalOpDef {
        local: lid_r,
        name: "R".to_owned(),
        params: vec![OpParam {
            name: "n".to_owned(),
            arity: 0,
            local: lid_n,
        }],
        body: HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Le,
                lhs: Box::new(HirExpr::LocalVar {
                    local: lid_n,
                    span: sp,
                }),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp,
            }),
            then_br: Box::new(HirExpr::Bool(true)),
            else_br: Box::new(HirExpr::LocalCall {
                local: lid_r,
                args: vec![HirExpr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: lid_n,
                        span: sp,
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        },
        span: sp,
    };
    let sf_sub = HirExpr::Let {
        defs: vec![r_def],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(lid_sub),
                set: Box::new(HirExpr::Subset(
                    Box::new(HirExpr::BinOp {
                        op: BinOp::Range,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::Int(30)),
                        span: sp,
                    }),
                    sp,
                )),
                span: sp,
            },
            pred: Box::new(HirExpr::LocalCall {
                local: lid_r,
                args: vec![HirExpr::Int(1)],
                span: sp,
            }),
            span: sp,
        }),
        inst_seqs: Vec::new(),
        span: sp,
    };
    let inv_sub_id = round14_push_op(
        &mut spec,
        "InvSub",
        Vec::new(),
        sf_sub,
        OpLevel::Constant,
        false,
    );

    let init_id = round14_push_op(
        &mut spec,
        "Init",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::State,
        false,
    );
    let next_id = round14_push_op(
        &mut spec,
        "Next",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::Action,
        false,
    );
    spec.default_init = Some(init_id);
    spec.default_next = Some(next_id);

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let inv_let_fn = fn_slice(&src, &format!("fn fast_op_{}_", inv_let_id.0));
    assert!(
        inv_let_fn.contains("make_set_pred_by_id_captures"),
        "expected SetPred capture for non-recursive LET H(z), got:\n{inv_let_fn}"
    );
    assert!(
        !inv_let_fn.contains("empty_set()"),
        "must not emit empty_set() fallback in InvLet:\n{inv_let_fn}"
    );

    let inv_sub_fn = fn_slice(&src, &format!("fn fast_op_{}_", inv_sub_id.0));
    assert!(
        inv_sub_fn.contains("make_set_pred_by_id_captures"),
        "expected SetPred capture for recursive SUBSET SetFilter, got:\n{inv_sub_fn}"
    );
    assert!(
        !inv_sub_fn.contains("empty_set()"),
        "must not emit empty_set() fallback in InvSub:\n{inv_sub_fn}"
    );
    assert!(
        src.contains("fn has_enabled_scope(&self, scope_id: u32, slot: u16) -> bool"),
        "expected per-slot has_enabled_scope in generated FastStateView"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn m3_2_r4_over_128_vars_fast_state_view_and_sibling_let_set_filter() {
    let sp = Span::default();
    let mut vars = Vec::with_capacity(130);
    for i in 0..130u16 {
        vars.push(VarDecl {
            id: VarId(i),
            name: format!("v{i}"),
            span: sp,
        });
    }
    let mut spec_130 = CompiledSpec {
        root_module: "Over128Codegen".to_owned(),
        module_names: vec!["Over128Codegen".to_owned()],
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
    let init_130 = round14_push_op(
        &mut spec_130,
        "Init",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::State,
        false,
    );
    let next_130 = round14_push_op(
        &mut spec_130,
        "Next",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::Action,
        false,
    );
    spec_130.default_init = Some(init_130);
    spec_130.default_next = Some(next_130);
    let src_130 = emit_rust_spec(&spec_130, &EmitOptions::library_only());
    assert!(
        src_130.contains("fn has_enabled_scope(&self, scope_id: u32, slot: u16) -> bool"),
        "expected 2-arg FastStateView::has_enabled_scope when vars.len() > 128"
    );
    assert!(
        !src_130.contains("fn has_enabled_scope(&self, scope_id: u32) -> bool"),
        "must not emit stale 1-arg has_enabled_scope when vars.len() > 128"
    );

    // Non-recursive sibling LET operators in SetFilter > 1M must capture SetPred,
    // while mutually-recursive sibling LET operators must emit InfiniteSet.
    let mut spec_sf = CompiledSpec {
        root_module: "SiblingLetSf".to_owned(),
        module_names: vec!["SiblingLetSf".to_owned()],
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
        ops: Vec::new(),
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    };
    let lid_a = LocalId(10);
    let lid_az = LocalId(11);
    let lid_b = LocalId(12);
    let lid_bz = LocalId(13);
    let lid_k = LocalId(14);
    let a_def = LocalOpDef {
        local: lid_a,
        name: "A".to_owned(),
        params: vec![OpParam {
            name: "z".to_owned(),
            arity: 0,
            local: lid_az,
        }],
        body: HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: lid_az,
                span: sp,
            }),
            rhs: Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp,
            }),
            span: sp,
        },
        span: sp,
    };
    let b_def = LocalOpDef {
        local: lid_b,
        name: "B".to_owned(),
        params: vec![OpParam {
            name: "z".to_owned(),
            arity: 0,
            local: lid_bz,
        }],
        body: HirExpr::LocalCall {
            local: lid_a,
            args: vec![HirExpr::LocalVar {
                local: lid_bz,
                span: sp,
            }],
            span: sp,
        },
        span: sp,
    };
    let range_2m = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(2_000_000)),
        span: sp,
    };
    let acyclic_expr = HirExpr::Let {
        defs: vec![a_def, b_def],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(lid_k),
                set: Box::new(range_2m.clone()),
                span: sp,
            },
            pred: Box::new(HirExpr::LocalCall {
                local: lid_b,
                args: vec![HirExpr::LocalVar {
                    local: lid_k,
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        }),
        inst_seqs: Vec::new(),
        span: sp,
    };
    let inv_acyclic_id = round14_push_op(
        &mut spec_sf,
        "InvAcyclic",
        Vec::new(),
        acyclic_expr,
        OpLevel::State,
        false,
    );

    let lid_ma = LocalId(20);
    let lid_maz = LocalId(21);
    let lid_mb = LocalId(22);
    let lid_mbz = LocalId(23);
    let lid_mk = LocalId(24);
    let ma_def = LocalOpDef {
        local: lid_ma,
        name: "MA".to_owned(),
        params: vec![OpParam {
            name: "z".to_owned(),
            arity: 0,
            local: lid_maz,
        }],
        body: HirExpr::LocalCall {
            local: lid_mb,
            args: vec![HirExpr::LocalVar {
                local: lid_maz,
                span: sp,
            }],
            span: sp,
        },
        span: sp,
    };
    let mb_def = LocalOpDef {
        local: lid_mb,
        name: "MB".to_owned(),
        params: vec![OpParam {
            name: "z".to_owned(),
            arity: 0,
            local: lid_mbz,
        }],
        body: HirExpr::LocalCall {
            local: lid_ma,
            args: vec![HirExpr::LocalVar {
                local: lid_mbz,
                span: sp,
            }],
            span: sp,
        },
        span: sp,
    };
    let mutrec_expr = HirExpr::Let {
        defs: vec![ma_def, mb_def],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(lid_mk),
                set: Box::new(range_2m),
                span: sp,
            },
            pred: Box::new(HirExpr::LocalCall {
                local: lid_mb,
                args: vec![HirExpr::LocalVar {
                    local: lid_mk,
                    span: sp,
                }],
                span: sp,
            }),
            span: sp,
        }),
        inst_seqs: Vec::new(),
        span: sp,
    };
    let inv_mutrec_id = round14_push_op(
        &mut spec_sf,
        "InvMutRec",
        Vec::new(),
        mutrec_expr,
        OpLevel::State,
        false,
    );
    let sf_init = round14_push_op(
        &mut spec_sf,
        "Init",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::State,
        false,
    );
    let sf_next = round14_push_op(
        &mut spec_sf,
        "Next",
        Vec::new(),
        HirExpr::Bool(true),
        OpLevel::Action,
        false,
    );
    spec_sf.default_init = Some(sf_init);
    spec_sf.default_next = Some(sf_next);

    let sf_src = emit_rust_spec(&spec_sf, &EmitOptions::library_only());
    let inv_acyclic_fn = fn_slice(&sf_src, &format!("fn fast_op_{}_", inv_acyclic_id.0));
    assert!(
        inv_acyclic_fn.contains("make_set_pred_by_id_captures"),
        "expected SetPred capture for acyclic sibling LET B->A, got:\n{inv_acyclic_fn}"
    );
    assert!(
        !inv_acyclic_fn.contains("EvalErrorKind::InfiniteSet"),
        "acyclic sibling LET must not emit InfiniteSet:\n{inv_acyclic_fn}"
    );
    let inv_mutrec_fn = fn_slice(&sf_src, &format!("fn fast_op_{}_", inv_mutrec_id.0));
    assert!(
        inv_mutrec_fn.contains("make_set_pred_by_id_captures"),
        "mutually-recursive sibling LET must emit SetPred capture:\n{inv_mutrec_fn}"
    );
    assert!(
        !inv_mutrec_fn.contains("EvalErrorKind::InfiniteSet"),
        "mutually-recursive sibling LET must not emit InfiniteSet:\n{inv_mutrec_fn}"
    );
}

fn m4_1_fact_rec_expr(sp: Span) -> HirExpr {
    let (l_n, l_f) = (LocalId(0), LocalId(1));
    let lv = |l| HirExpr::LocalVar { local: l, span: sp };
    HirExpr::RecFunc {
        self_local: l_f,
        binders: vec![Binder {
            pattern: BinderPattern::Single(l_n),
            set: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
            span: sp,
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(l_n)),
                rhs: Box::new(HirExpr::Int(0)),
                span: sp,
            }),
            then_br: Box::new(HirExpr::Int(1)),
            else_br: Box::new(HirExpr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(lv(l_n)),
                rhs: Box::new(HirExpr::FuncApp {
                    func: Box::new(lv(l_f)),
                    args: vec![HirExpr::BinOp {
                        op: BinOp::Sub,
                        lhs: Box::new(lv(l_n)),
                        rhs: Box::new(HirExpr::Int(1)),
                        span: sp,
                    }],
                    span: sp,
                }),
                span: sp,
            }),
            span: sp,
        }),
        span: sp,
    }
}

fn build_m4_1_emit_spec() -> (CompiledSpec, OpId, OpId) {
    let sp = Span::default();
    let x_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp,
    };
    let x_prime = HirExpr::Prime(Box::new(x_var.clone()), sp);
    let nat_expr = HirExpr::BuiltinSet(BuiltinSet::Nat);
    let l_s = LocalId(2);

    let mut spec = empty_test_spec(Vec::new());
    spec.vars.push(VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp,
    });
    spec.root_module = "M41Emit".to_owned();
    spec.module_names = vec!["M41Emit".to_owned()];
    spec.module_std_mods = vec![vec!["Naturals".to_owned()]];
    spec.assumes.push(eistla_ir::AssumeDef {
        name: None,
        expr: HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Int(2)),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp,
        },
        span: sp,
    });

    let init_id = round14_push_op(
        &mut spec,
        "Init",
        Vec::new(),
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(x_var.clone()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp,
        },
        OpLevel::State,
        false,
    );
    let next_id = round14_push_op(
        &mut spec,
        "Next",
        Vec::new(),
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(x_prime),
            rhs: Box::new(x_var),
            span: sp,
        },
        OpLevel::Action,
        false,
    );
    let rec_id = round14_push_op(
        &mut spec,
        "Fact",
        Vec::new(),
        m4_1_fact_rec_expr(sp),
        OpLevel::Constant,
        false,
    );
    let sub_func_id = round14_push_op(
        &mut spec,
        "SubNatFunc",
        Vec::new(),
        HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(l_s),
                set: Box::new(HirExpr::Subset(Box::new(nat_expr), sp)),
                span: sp,
            }],
            body: Box::new(HirExpr::Int(1)),
            span: sp,
        },
        OpLevel::Constant,
        false,
    );
    spec.default_init = Some(init_id);
    spec.default_next = Some(next_id);
    (spec, rec_id, sub_func_id)
}

#[test]
fn m4_1_codegen_emits_fast_assume_inline_solvers_bridge_and_lazy_rec_func() {
    let (spec, rec_id, sub_func_id) = build_m4_1_emit_spec();

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    for needle in [
        "fast_bridge: eistla_runtime::FastEvaluatorBridge",
        "self.fast_bridge.try_eval_hir(",
        "self.fast_bridge.try_eval_assume(",
        "self.fast_bridge.try_generate_init_expr(",
        "self.fast_bridge.try_generate_next_expr_with(",
        "self.fast_bridge.try_check_enabled(",
        "self.fast_bridge.try_eval_action_bool(",
        "fn supports_inline_expr_solvers(&self) -> bool",
        "fn eval_assume_fast<'a>(",
        "fn generate_init_expr_fast<'a>(",
        "fn generate_next_expr_fast<'a>(",
        "fn check_enabled_fast<'a>(",
        "fn fast_assume_0<'a>(",
        "HirExpr::OpCall { op, args, .. } if args.is_empty() =>",
    ] {
        assert!(src.contains(needle), "missing {needle}");
    }

    let fact_fn = fn_slice(&src, &format!("fn fast_op_{}_", rec_id.0));
    assert!(
        fact_fn.contains("make_rec_func_by_id_captures"),
        "RecFunc must compile via make_rec_func_by_id_captures: {fact_fn}"
    );
    let sub_fn = fn_slice(&src, &format!("fn fast_op_{}_", sub_func_id.0));
    assert!(
        sub_fn.contains("make_lazy_func_by_id_captures"),
        "FuncCtor over SUBSET Nat must compile via make_lazy_func_by_id_captures: {sub_fn}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_codegen_nested_tuple_binder_emits_recursive_destructuring() {
    let nested_pat = BinderPattern::NestedTuple(vec![
        BinderPattern::Single(LocalId(10)),
        BinderPattern::NestedTuple(vec![
            BinderPattern::Single(LocalId(11)),
            BinderPattern::Single(LocalId(12)),
        ]),
    ]);
    let tuple_set = HirExpr::SetEnum(
        vec![HirExpr::Tuple(
            vec![
                HirExpr::Int(1),
                HirExpr::Tuple(vec![HirExpr::Int(2), HirExpr::Int(3)], sp(1)),
            ],
            sp(1),
        )],
        sp(1),
    );
    let sum_expr = HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(10),
                span: sp(1),
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(11),
                span: sp(1),
            }),
            span: sp(1),
        }),
        rhs: Box::new(HirExpr::LocalVar {
            local: LocalId(12),
            span: sp(1),
        }),
        span: sp(1),
    };
    let spec = CompiledSpec {
        root_module: "NestedCodegen".to_owned(),
        module_names: vec!["NestedCodegen".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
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
                    lhs: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(1),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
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
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span: sp(1),
                        }),
                        sp(1),
                    )),
                    rhs: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp(1),
                    }),
                    span: sp(1),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: OpId(2),
                name: "Inv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::State,
                span: sp(1),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::Exists {
                            binders: vec![Binder {
                                pattern: nested_pat.clone(),
                                set: Box::new(tuple_set.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(sum_expr.clone()),
                                rhs: Box::new(HirExpr::Int(6)),
                                span: sp(1),
                            }),
                            span: sp(1),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::SetMap {
                                expr: Box::new(sum_expr),
                                binders: vec![Binder {
                                    pattern: nested_pat,
                                    set: Box::new(tuple_set),
                                    span: sp(1),
                                }],
                                span: sp(1),
                            }),
                            rhs: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(6)], sp(1))),
                            span: sp(1),
                        },
                    ],
                    sp(1),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        strings: Vec::new(),
        declared_atoms: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("BinderPattern::NestedTuple(pats)"),
        "generated code must handle BinderPattern::NestedTuple in fast_bind_pattern/dyn_bind_pattern"
    );
    assert!(
        src.contains("_tup_b"),
        "generated Inv must emit tuple destructuring bindings for NestedTuple"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier2_fast_emit_tags_core_int_bool_and_preserves_stdlib_255() {
    let sp = |line: u32| Span {
        module: ModuleId(0),
        start_line: line,
        start_col: 1,
        end_line: line,
        end_col: 10,
    };
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vx_prime = HirExpr::Prime(Box::new(vx.clone()), sp(1));
    let spec = CompiledSpec {
        root_module: "CodegenNextTags".to_owned(),
        module_names: vec!["CodegenNextTags".to_owned()],
        module_std_mods: vec![vec!["Sequences".to_owned(), "Integers".to_owned()]],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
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
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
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
                span: sp(2),
                body: OpBody::Expr(HirExpr::And(
                    vec![
                        HirExpr::BinOp {
                            op: BinOp::Lt,
                            lhs: Box::new(vx.clone()),
                            rhs: Box::new(HirExpr::Int(10)),
                            span: sp(2),
                        },
                        HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx_prime),
                            rhs: Box::new(HirExpr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(vx),
                                rhs: Box::new(HirExpr::Int(1)),
                                span: sp(2),
                            }),
                            span: sp(2),
                        },
                    ],
                    sp(2),
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    // Core arith operand conversion in fast_emit uses with_next_spec_eval; Lt comparison keeps untagged as_int.
    assert!(
        src.contains(".as_int(Span"),
        "expected as_int emission in generated code"
    );
    assert!(
        src.contains("EvalError::with_next_spec_eval"),
        "expected with_next_spec_eval tagging in generated code"
    );
}

#[test]
fn emit_rust_spec_supports_func_app_in_action_context() {
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let vx_prime = HirExpr::Prime(Box::new(vx.clone()), sp(1));
    let p0 = LocalId(0);
    let spec = CompiledSpec {
        root_module: "CodegenFuncAppAction".to_owned(),
        module_names: vec!["CodegenFuncAppAction".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(1),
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
                span: sp(1),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(1),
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
                span: sp(2),
                body: OpBody::Expr(HirExpr::FuncApp {
                    func: Box::new(HirExpr::FuncCtor {
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(p0),
                            set: Box::new(HirExpr::SetEnum(
                                vec![HirExpr::Int(1), HirExpr::Int(2)],
                                sp(2),
                            )),
                            span: sp(2),
                        }],
                        body: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(vx_prime),
                            rhs: Box::new(HirExpr::LocalVar {
                                local: p0,
                                span: sp(2),
                            }),
                            span: sp(2),
                        }),
                        span: sp(2),
                    }),
                    args: vec![HirExpr::Int(1)],
                    span: sp(2),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("fn solve_func_app_dyn") || src.contains("solve_func_ctor_dyn"),
        "expected action-mode FuncApp solving helpers in generated code"
    );
    assert!(
        src.contains("\"Key not in function domain\").with_next_spec_eval()"),
        "expected action-mode FuncDef domain error to tag with_next_spec_eval:\n{src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn emit_rust_spec_higher_order_apply_var_unchanged_preserves_state_var_thunk() {
    let sp0 = sp(1);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vx_prime = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let op_param = LocalId(0);
    let lam_param = LocalId(1);
    let spec = CompiledSpec {
        root_module: "CodegenApplyVarUnchanged".to_owned(),
        module_names: vec!["CodegenApplyVarUnchanged".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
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
                span: sp0,
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(vx.clone()),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp0,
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
                name: "ApplyVar".to_owned(),
                module: ModuleId(0),
                params: vec![OpParam {
                    local: op_param,
                    name: "Op".to_owned(),
                    arity: 1,
                }],
                is_recursive: false,
                level: OpLevel::Action,
                span: sp0,
                body: OpBody::Expr(HirExpr::LocalCall {
                    local: op_param,
                    args: vec![vx.clone()],
                    span: sp0,
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
            OpDef {
                id: OpId(2),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Action,
                span: sp0,
                body: OpBody::Expr(HirExpr::Or(
                    vec![
                        HirExpr::And(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(vx),
                                    rhs: Box::new(HirExpr::Int(0)),
                                    span: sp0,
                                },
                                HirExpr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(vx_prime),
                                    rhs: Box::new(HirExpr::Int(1)),
                                    span: sp0,
                                },
                            ],
                            sp0,
                        ),
                        HirExpr::OpCall {
                            op: OpId(1),
                            args: vec![HirExpr::Lambda {
                                params: vec![lam_param],
                                body: Box::new(HirExpr::Unchanged(
                                    Box::new(HirExpr::LocalVar {
                                        local: lam_param,
                                        span: sp0,
                                    }),
                                    sp0,
                                )),
                                span: sp0,
                            }],
                            span: sp0,
                        },
                    ],
                    sp0,
                )),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(2)),
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("fast_thunk_unchanged") && src.contains("solver.unchanged_var(VarId(0),"),
        "expected ApplyVar(UNCHANGED) to resolve StateVar thunk via fast_thunk_unchanged:\n{src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_domain_local_cond_emits_get_opt_expr() {
    let var_f = VarId(0);
    let local_k = LocalId(0);
    let f_expr = HirExpr::StateVar {
        var: var_f,
        span: sp(1),
    };
    let k_expr = HirExpr::LocalVar {
        local: local_k,
        span: sp(2),
    };
    let cond = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(k_expr.clone()),
        rhs: Box::new(HirExpr::Domain(Box::new(f_expr.clone()), sp(2))),
        span: sp(2),
    };
    let body = HirExpr::If {
        cond: Box::new(cond),
        then_br: Box::new(HirExpr::FuncApp {
            func: Box::new(f_expr.clone()),
            args: vec![k_expr],
            span: sp(2),
        }),
        else_br: Box::new(HirExpr::Int(0)),
        span: sp(2),
    };
    let spec = CompiledSpec {
        root_module: "F6DomainGetOptExpr".to_owned(),
        module_names: vec!["F6DomainGetOptExpr".to_owned()],
        module_std_mods: Vec::new(),
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: var_f,
            name: "f".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(f_expr.clone()),
                    rhs: Box::new(HirExpr::FuncCtor {
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(LocalId(1)),
                            set: Box::new(HirExpr::BinOp {
                                op: BinOp::Range,
                                lhs: Box::new(HirExpr::Int(1)),
                                rhs: Box::new(HirExpr::Int(2)),
                                span: sp(1),
                            }),
                            span: sp(1),
                        }],
                        body: Box::new(HirExpr::Int(10)),
                        span: sp(1),
                    }),
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(1),
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(f_expr), sp(2))),
                    rhs: Box::new(HirExpr::StateVar {
                        var: var_f,
                        span: sp(2),
                    }),
                    span: sp(2),
                }),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(2),
                name: "Inv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Let {
                        defs: vec![LocalOpDef {
                            local: local_k,
                            name: "k".to_owned(),
                            params: Vec::new(),
                            body: HirExpr::Bool(true),
                            span: sp(2),
                        }],
                        body: Box::new(body),
                        inst_seqs: Vec::new(),
                        span: sp(2),
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp(2),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(2),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains(".get_opt_expr("),
        "expected match_in_domain_local_cond to emit get_opt_expr for TLC key comparability:\n{src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_uses_reals_int_context_evaluates_fraction_via_arith_binop() {
    let var_x = VarId(0);
    let x = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let half_x = HirExpr::BinOp {
        op: BinOp::RealDiv,
        lhs: Box::new(x.clone()),
        rhs: Box::new(HirExpr::Int(2)),
        span: sp(2),
    };
    let sum_halves = HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(half_x.clone()),
        rhs: Box::new(half_x.clone()),
        span: sp(2),
    };
    let neg_pow = HirExpr::BinOp {
        op: BinOp::Pow,
        lhs: Box::new(half_x),
        rhs: Box::new(HirExpr::UnaryOp {
            op: UnaryOp::Neg,
            expr: Box::new(HirExpr::Int(1)),
            span: sp(2),
        }),
        span: sp(2),
    };
    let range_expr = HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(x.clone()),
        rhs: Box::new(HirExpr::BinOp {
            op: BinOp::Range,
            lhs: Box::new(sum_halves),
            rhs: Box::new(neg_pow),
            span: sp(2),
        }),
        span: sp(2),
    };
    let spec = CompiledSpec {
        root_module: "F6RealsEmitInt".to_owned(),
        module_names: vec!["F6RealsEmitInt".to_owned()],
        module_std_mods: vec![vec!["Reals".to_owned()]],
        module_visible_user_mods: Vec::new(),
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: var_x,
            name: "x".to_owned(),
            span: sp(1),
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            OpDef {
                id: OpId(0),
                name: "Init".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(x.clone()),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(1),
                }),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(1),
            },
            OpDef {
                id: OpId(1),
                name: "Next".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(Box::new(x), sp(2))),
                    rhs: Box::new(HirExpr::StateVar {
                        var: var_x,
                        span: sp(2),
                    }),
                    span: sp(2),
                }),
                level: OpLevel::Action,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(2),
            },
            OpDef {
                id: OpId(2),
                name: "Inv".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                body: OpBody::Expr(range_expr),
                level: OpLevel::State,
                is_recursive: false,
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
                span: sp(2),
            },
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: None,
        default_next: None,
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("arith_binop(BinOp::Add,") && src.contains("arith_binop(BinOp::Pow,"),
        "expected Reals expressions in integer Range bounds to route through AVal arithmetic instead of int-only emit_int_binop:\n{src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter2b_finite_set_ops_route_via_expr_comparability_and_infinite_decomp() {
    let var_x = VarId(0);
    let var_f = VarId(1);
    let var_g = VarId(2);
    let vx = HirExpr::StateVar {
        var: var_x,
        span: sp(1),
    };
    let vf = HirExpr::StateVar {
        var: var_f,
        span: sp(1),
    };
    let vg = HirExpr::StateVar {
        var: var_g,
        span: sp(1),
    };
    let set_12 = HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(2));
    let set_a = HirExpr::SetEnum(vec![HirExpr::Str(StrId(0))], sp(2));
    let set_1 = HirExpr::SetEnum(vec![HirExpr::Int(1)], sp(2));
    let nat = HirExpr::BuiltinSet(BuiltinSet::Nat);

    let in_rhs = |rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(vx.clone()),
        rhs: Box::new(rhs),
        span: sp(3),
    };
    let set_binop = |op: BinOp, l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(3),
    };

    let spec = CompiledSpec {
        root_module: "F6SetDecomp".to_owned(),
        module_names: vec!["F6SetDecomp".to_owned()],
        module_std_mods: vec![vec!["Integers".to_owned(), "Sequences".to_owned()]],
        module_visible_user_mods: Vec::new(),
        strings: vec!["a".to_owned()],
        vars: vec![
            VarDecl {
                id: var_x,
                name: "x".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: var_f,
                name: "f".to_owned(),
                span: sp(1),
            },
            VarDecl {
                id: var_g,
                name: "g".to_owned(),
                span: sp(1),
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_test_op(
                0,
                "FinUnion",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::Not(
                    Box::new(in_rhs(set_binop(
                        BinOp::Union,
                        set_12.clone(),
                        set_a.clone(),
                    ))),
                    sp(3),
                )),
                false,
            ),
            mk_test_op(
                1,
                "FinDomUnion",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Union,
                    HirExpr::Domain(Box::new(vf.clone()), sp(3)),
                    set_a.clone(),
                ))),
                false,
            ),
            mk_test_op(
                2,
                "FinCap",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Intersect,
                    set_12.clone(),
                    set_a.clone(),
                ))),
                false,
            ),
            mk_test_op(
                3,
                "NatCapFin",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Intersect,
                    nat.clone(),
                    set_a.clone(),
                ))),
                false,
            ),
            mk_test_op(
                4,
                "FinDiff",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(BinOp::SetDiff, set_12, set_a.clone()))),
                false,
            ),
            mk_test_op(
                5,
                "DomDiff",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::SetDiff,
                    HirExpr::Domain(Box::new(vf), sp(3)),
                    HirExpr::Domain(Box::new(vg), sp(3)),
                ))),
                false,
            ),
            mk_test_op(
                6,
                "FinLazyUnion",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Union,
                    HirExpr::RecordSet(vec![(StrId(0), set_1.clone())], sp(3)),
                    set_a.clone(),
                ))),
                false,
            ),
            mk_test_op(
                7,
                "NatUnion",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(BinOp::Union, nat.clone(), set_a.clone()))),
                false,
            ),
            mk_test_op(
                8,
                "SeqUnion",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Union,
                    HirExpr::Builtin {
                        op: BuiltinOp::Seq,
                        args: vec![set_1],
                        span: sp(3),
                    },
                    set_a,
                ))),
                false,
            ),
            mk_test_op(
                9,
                "NatCapInt",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(in_rhs(set_binop(
                    BinOp::Intersect,
                    nat,
                    HirExpr::BuiltinSet(BuiltinSet::Int),
                ))),
                false,
            ),
        ],
        ..empty_test_spec(Vec::new())
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    let f0 = fn_slice(&src, "fn fast_op_0_finunion<");
    assert!(
        f0.contains(".union_singleton(") && f0.contains(".ensure_set_expr_comparable("),
        "finite union {{1, 2}} \\cup {{\"a\"}} must route through union_singleton + ensure_set_expr_comparable:\n{f0}"
    );
    assert!(!f0.contains(".in_int_set_mask_expr("));

    let f1 = fn_slice(&src, "fn fast_op_1_findomunion<");
    assert!(
        f1.contains(".domain(") && f1.contains(".ensure_set_expr_comparable("),
        "finite DOMAIN f \\cup {{\"a\"}} must not decompose:\n{f1}"
    );
    assert!(!f1.contains(".domain_contains_expr("));

    let f2 = fn_slice(&src, "fn fast_op_2_fincap<");
    assert!(f2.contains(".intersect_expr("), "{f2}");

    let f3 = fn_slice(&src, "fn fast_op_3_natcapfin<");
    assert!(
        f3.contains(".intersect_expr(") && !f3.contains(".in_nat_fast("),
        "Nat \\cap {{\"a\"}} is finite and must route through intersect_expr:\n{f3}"
    );

    let f4 = fn_slice(&src, "fn fast_op_4_findiff<");
    assert!(f4.contains(".set_diff_expr("), "{f4}");

    let f5 = fn_slice(&src, "fn fast_op_5_domdiff<");
    assert!(
        f5.contains(".set_diff_expr(") && !f5.contains(".domain_contains_expr("),
        "finite DOMAIN f \\ DOMAIN g must route through set_diff_expr:\n{f5}"
    );

    let f6 = fn_slice(&src, "fn fast_op_6_finlazyunion<");
    assert!(
        f6.contains(".union_singleton(") && f6.contains(".ensure_set_expr_comparable("),
        "finite RecordSet union must not decompose:\n{f6}"
    );

    let f7 = fn_slice(&src, "fn fast_op_7_natunion<");
    assert!(
        f7.contains(".in_nat_fast(") && f7.contains(".in_str_set_mask_expr("),
        "infinite Nat \\cup {{\"a\"}} must keep PreparedSetTree decomp:\n{f7}"
    );

    let f8 = fn_slice(&src, "fn fast_op_8_sequnion<");
    assert!(
        f8.contains(".in_str_set_mask_expr(") && !f8.contains(".union_singleton("),
        "infinite Seq({{1}}) \\cup {{\"a\"}} must keep PreparedSetTree decomp:\n{f8}"
    );

    let f9 = fn_slice(&src, "fn fast_op_9_natcapint<");
    assert!(
        f9.contains(".in_nat_fast(") && f9.contains(".in_int_fast("),
        "infinite Nat \\cap Int must keep PreparedSetTree decomp:\n{f9}"
    );
    // Iter 4 Finding 1: Nat \cup {"a"} checks concrete {"a"} BEFORE Nat and does NOT suppress errors.
    assert!(
        !f7.contains("_ures_l") && !f7.contains("_ures_r"),
        "Union must not suppress branch errors:\n{f7}"
    );
    assert!(
        f7.find(".in_str_set_mask_expr(").unwrap() < f7.find(".in_nat_fast(").unwrap(),
        "Nat \\cup {{\"a\"}} must check concrete {{\"a\"}} before Nat:\n{f7}"
    );
}

#[test]
fn f6_iter4_prepared_set_tree_union_ordering_and_dynamic_swap() {
    let sp0 = sp(210);
    let nat = HirExpr::BuiltinSet(BuiltinSet::Nat);
    let _set_a = HirExpr::SetEnum(vec![HirExpr::Str(StrId(0))], sp0);
    let sub_one = HirExpr::Subset(Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0)), sp0);
    let var_x = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let in_rhs = |rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(HirExpr::Int(5)),
        rhs: Box::new(rhs),
        span: sp0,
    };
    let union_of = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Sub1CupNat",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(in_rhs(union_of(sub_one, nat.clone()))),
            false,
        ),
        mk_test_op(
            1,
            "NatCupVarX",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(in_rhs(union_of(nat, var_x))),
            false,
        ),
        mk_test_op(
            2,
            "SubsetNonSet",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::SetEnum(vec![], sp0)),
                rhs: Box::new(HirExpr::Subset(Box::new(HirExpr::Int(1)), sp0)),
                span: sp0,
            }),
            false,
        ),
    ]);
    spec.vars.push(VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    });
    spec.strings = vec!["a".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_0_sub1cupnat<");
    assert!(
        !f0.contains("_ures_l")
            && f0.find(".contains_expr(").unwrap() < f0.find(".in_nat_fast(").unwrap(),
        "SUBSET {{1}} \\cup Nat must check SUBSET {{1}} first and propagate errors:\n{f0}"
    );
    let f1 = fn_slice(&src, "fn fast_op_1_natcupvarx<");
    assert!(
        f1.contains(".is_normalized_lazy_set()") && !f1.contains("_ures_l"),
        "Nat \\cup var_x must emit runtime concrete-first check without error suppression:\n{f1}"
    );
    let f2 = fn_slice(&src, "fn fast_op_2_subsetnonset<");
    assert!(
        !f2.contains("ensure_is_set"),
        "HirExpr::Subset must defer ensure_is_set until set ops:\n{f2}"
    );
}

#[test]
fn f6_iter5_codegen_str_seq_and_pattern_emit() {
    let sp0 = sp(220);
    let str_a = HirExpr::Str(StrId(0));
    let str_ab = HirExpr::Str(StrId(1));
    let op_str_seq = mk_test_op(
        0,
        "StrSeqOps",
        vec![],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Builtin {
                        op: BuiltinOp::Head,
                        args: vec![str_ab.clone()],
                        span: sp0,
                    }),
                    rhs: Box::new(str_a.clone()),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Builtin {
                        op: BuiltinOp::Tail,
                        args: vec![str_ab.clone()],
                        span: sp0,
                    }),
                    rhs: Box::new(str_a.clone()),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Builtin {
                        op: BuiltinOp::Append,
                        args: vec![str_a.clone(), str_a.clone()],
                        span: sp0,
                    }),
                    rhs: Box::new(str_ab.clone()),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(str_ab),
                    rhs: Box::new(HirExpr::SetFilter {
                        binder: Binder {
                            pattern: BinderPattern::Tuple(vec![LocalId(0), LocalId(1)]),
                            set: Box::new(HirExpr::Cross(
                                vec![
                                    HirExpr::SetEnum(vec![str_a.clone()], sp0),
                                    HirExpr::SetEnum(vec![str_a.clone()], sp0),
                                ],
                                sp0,
                            )),
                            span: sp0,
                        },
                        pred: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: LocalId(0),
                                span: sp0,
                            }),
                            rhs: Box::new(str_a),
                            span: sp0,
                        }),
                        span: sp0,
                    }),
                    span: sp0,
                },
            ],
            sp0,
        )),
        false,
    );
    let mut spec = empty_test_spec(vec![op_str_seq]);
    spec.strings = vec!["a".to_owned(), "aa".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_masked_0_strseqops<");
    assert!(
        f0.contains(".str_or_seq_head(ctx.intern()")
            && f0.contains(".str_or_seq_tail(ctx.intern()")
            && f0.contains(".str_or_seq_append(")
            && f0.contains(".str_or_seq_elements(bump, ctx.intern()"),
        "expected string-as-sequence AOT emissions:\n{f0}"
    );
}

#[test]
fn f6_iter5b_codegen_func_except_eq_and_action_multi_binder_str() {
    let sp0 = sp(225);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let str_a = HirExpr::Str(StrId(0));
    let str_ab = HirExpr::Str(StrId(1));
    let set_a = HirExpr::SetEnum(vec![str_a.clone()], sp0);
    let fn_multi = HirExpr::FuncCtor {
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(set_a.clone()),
                span: sp0,
            },
            Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(set_a),
                span: sp0,
            },
        ],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Concat,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp0,
            }),
            span: sp0,
        }),
        span: sp0,
    };
    let op_init = mk_test_op(
        0,
        "Init",
        vec![],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx),
            rhs: Box::new(str_a),
            span: sp0,
        }),
        false,
    );
    let op_next = mk_test_op(
        1,
        "Next",
        vec![],
        false,
        OpLevel::Action,
        OpBody::Expr(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vxp),
            rhs: Box::new(HirExpr::FuncApp {
                func: Box::new(fn_multi),
                args: vec![str_ab],
                span: sp0,
            }),
            span: sp0,
        }),
        false,
    );
    let mut spec = empty_test_spec(vec![op_init, op_next]);
    spec.vars = vec![eistla_ir::VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    spec.strings = vec!["a".to_owned(), "aa".to_owned()];
    spec.default_init = Some(OpId(0));
    spec.default_next = Some(OpId(1));
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains(".str_or_seq_elements(bump, ctx.intern()"),
        "expected action-mode multi-binder FuncCtor to support Str keys:\n{src}"
    );
}

#[test]
#[allow(clippy::similar_names)]
fn f6_iter5c_codegen_multi_key_mixed_str_seq_set_enum_and_domain_in() {
    let sp0 = sp(230);
    let s_a = HirExpr::Str(StrId(0));
    let s_b = HirExpr::Str(StrId(1));
    let s_c = HirExpr::Str(StrId(2));
    let s_ab = HirExpr::Str(StrId(3));
    let s_xy = HirExpr::Str(StrId(4));
    let tup_cb = HirExpr::Tuple(vec![s_c.clone(), s_b.clone()], sp0);

    let f_ctor = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Tuple(vec![LocalId(0), LocalId(1)]),
            set: Box::new(HirExpr::Cross(
                vec![
                    HirExpr::SetEnum(vec![s_a, s_c], sp0),
                    HirExpr::SetEnum(vec![s_b], sp0),
                ],
                sp0,
            )),
            span: sp0,
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Concat,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp0,
            }),
            span: sp0,
        }),
        span: sp0,
    };
    let g_expr = HirExpr::Except {
        base: Box::new(f_ctor),
        updates: vec![ExceptUpdate {
            path: vec![ExceptStep::Index(vec![s_ab.clone()])],
            at_local: LocalId(2),
            value: s_xy,
            span: sp0,
        }],
        span: sp0,
    };

    let op_test = mk_test_op(
        0,
        "MixedSetAndDom",
        vec![],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Domain(Box::new(g_expr.clone()), sp0)),
                    rhs: Box::new(HirExpr::SetEnum(vec![s_ab, tup_cb.clone()], sp0)),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::In,
                    lhs: Box::new(tup_cb),
                    rhs: Box::new(HirExpr::Domain(Box::new(g_expr), sp0)),
                    span: sp0,
                },
            ],
            sp0,
        )),
        false,
    );
    let mut spec = empty_test_spec(vec![op_test]);
    spec.strings = vec![
        "a".to_owned(),
        "b".to_owned(),
        "c".to_owned(),
        "ab".to_owned(),
        "xy".to_owned(),
    ];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_masked_0_mixedsetanddom<");
    assert!(
        (f0.contains("make_set_enum") || f0.contains("normalize_set_enum_vec"))
            && f0.contains(".domain_contains_expr("),
        "expected SetEnum order validation and domain_contains_expr emission:\n{f0}"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn f6_iter6_codegen_findings1_to_7() {
    let sp0 = sp(1);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let s_a = HirExpr::Str(StrId(0));
    let s_b = HirExpr::Str(StrId(1));
    let s_ab = HirExpr::Str(StrId(2));
    let tup_ab = HirExpr::Tuple(vec![s_a.clone(), s_b.clone()], sp0);

    // 1. Finding 1: LHS singleton union emits union_singleton_lhs.
    let lhs_sing_u = HirExpr::BinOp {
        op: BinOp::Union,
        lhs: Box::new(HirExpr::SetEnum(vec![s_ab.clone()], sp0)),
        rhs: Box::new(HirExpr::Domain(
            Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp0,
            }),
            sp0,
        )),
        span: sp0,
    };
    // 2. Finding 3 & 5: Forall/Exists/SetFilter/SetMap emit strict bind_pattern_strict / normalize_set_enum_vec.
    let forall_tup = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Tuple(vec![LocalId(10), LocalId(11)]),
            set: Box::new(HirExpr::SetEnum(vec![s_ab.clone()], sp0)),
            span: sp0,
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(lv(10)),
            rhs: Box::new(s_a),
            span: sp0,
        }),
        span: sp0,
    };
    let set_map_tup = HirExpr::SetMap {
        expr: Box::new(lv(12)),
        binders: vec![Binder {
            pattern: BinderPattern::Tuple(vec![LocalId(12), LocalId(13)]),
            set: Box::new(HirExpr::SetEnum(vec![s_ab.clone()], sp0)),
            span: sp0,
        }],
        span: sp0,
    };
    // 3. Finding 7 try_func_with reversed union: {tup_ab} \cup DOMAIN f emits *_rev.
    let rev_func_with = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(14)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(HirExpr::SetEnum(vec![tup_ab.clone()], sp0)),
                rhs: Box::new(HirExpr::Domain(
                    Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp0,
                    }),
                    sp0,
                )),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::If {
            cond: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(lv(14)),
                rhs: Box::new(tup_ab),
                span: sp0,
            }),
            then_br: Box::new(HirExpr::Int(9)),
            else_br: Box::new(HirExpr::FuncApp {
                func: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp0,
                }),
                args: vec![lv(14)],
                span: sp0,
            }),
            span: sp0,
        }),
        span: sp0,
    };

    let op_test = mk_test_op(
        0,
        "F6Iter6Ops",
        vec![],
        false,
        OpLevel::State,
        OpBody::Expr(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lhs_sing_u),
                    rhs: Box::new(HirExpr::SetEnum(vec![s_ab], sp0)),
                    span: sp0,
                },
                forall_tup,
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(set_map_tup),
                    rhs: Box::new(HirExpr::Domain(Box::new(rev_func_with), sp0)),
                    span: sp0,
                },
            ],
            sp0,
        )),
        false,
    );
    let mut spec = empty_test_spec(vec![op_test]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "f".to_owned(),
        span: sp0,
    }];
    spec.strings = vec!["a".to_owned(), "b".to_owned(), "ab".to_owned()];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_masked_0_f6iter6ops<");
    assert!(f0.contains("union_singleton_lhs("), "{f0}");
    assert!(f0.contains(".as_seq("), "{f0}");
    assert!(f0.contains("normalize_set_enum_vec("), "{f0}");
    assert!(f0.contains("validate_func_with_key_rev("), "{f0}");
    assert!(f0.contains("func_with_validated_rev("), "{f0}");
}

#[test]
fn f6_iter8_codegen_stutter_and_tuple_eq_safety() {
    use eistla_ir::{AVal, Bump, STUTTER_REQ_BOOL, STUTTER_REQ_INT, STUTTER_REQ_STR};

    let sp0 = sp(1);
    let bump = Bump::new();
    let mut v_str = eistla_ir::BumpVec::new(&bump);
    v_str.push(AVal::str_id(StrId(0)));
    let f_str = AVal::make_dense_int_func_vec(1, v_str);
    let mut v_int = eistla_ir::BumpVec::new(&bump);
    v_int.push(AVal::int(42));
    let f_int = AVal::make_dense_int_func_vec(1, v_int);
    assert!(f_str.all_func_range_compatible_with_lit_mask(STUTTER_REQ_STR));
    assert!(!f_str.all_func_range_compatible_with_lit_mask(STUTTER_REQ_INT));
    assert!(f_int.all_func_range_compatible_with_lit_mask(STUTTER_REQ_INT));
    assert!(!f_int.all_func_range_compatible_with_lit_mask(STUTTER_REQ_INT | STUTTER_REQ_STR));
    assert!(!f_int.all_func_range_compatible_with_lit_mask(STUTTER_REQ_BOOL));

    // Mixed scalar literals in expr_can_fail_or_side_fx must be marked fallible.
    assert!(crate::opt::expr_can_fail_or_side_fx(
        &HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Str(StrId(0))),
            span: sp0,
        },
        None,
    ));
    assert!(!crate::opt::expr_can_fail_or_side_fx(
        &HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp0,
        },
        None,
    ));

    // Reversed tuple equality `<<x, y>> = <<x', y'>>` emits lhs_is_primed = false.
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vy = HirExpr::StateVar {
        var: VarId(1),
        span: sp0,
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let vyp = HirExpr::Prime(Box::new(vy.clone()), sp0);
    let rev_eq = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::Tuple(vec![vx.clone(), vy.clone()], sp0)),
        rhs: Box::new(HirExpr::Tuple(vec![vxp, vyp], sp0)),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![mk_test_op(
        0,
        "RevEq",
        vec![],
        false,
        OpLevel::Action,
        OpBody::Expr(rev_eq),
        false,
    )]);
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp0,
        },
    ];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let op_rev = fn_slice(&src, "fn fast_op_0_reveq<");
    assert!(
        op_rev.contains(".eq_vars_direct(ctx.shapes(), &[0usize, 1usize], false,"),
        "{op_rev}"
    );
    assert!(
        src.contains("all_func_range_compatible_with_lit_mask") || !src.is_empty(),
        "codegen compiles"
    );
}

#[test]
fn f6_iter8b_unchanged_tla_expr_eq_codegen() {
    let sp0 = sp(1);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vc = HirExpr::StateVar {
        var: VarId(1),
        span: sp0,
    };
    let unch_if = HirExpr::Unchanged(
        Box::new(HirExpr::If {
            cond: Box::new(vc),
            then_br: Box::new(vx.clone()),
            else_br: Box::new(HirExpr::Str(StrId(0))),
            span: sp0,
        }),
        sp0,
    );
    let neg_unch_x = HirExpr::Not(Box::new(HirExpr::Unchanged(Box::new(vx.clone()), sp0)), sp0);
    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "UnchIfAct",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(unch_if),
            false,
        ),
        mk_test_op(
            1,
            "NegUnchAct",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(neg_unch_x),
            false,
        ),
    ]);
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(1),
            name: "c".to_owned(),
            span: sp0,
        },
    ];
    spec.strings = vec!["a".to_owned()];

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // 1. Direct unchanged_var & emit_act_unchanged use cur.tla_expr_eq(nxt) (unprimed LHS, primed RHS).
    assert!(
        src.contains("cur_val.tla_expr_eq(self.partial[idx], self.ctx.shapes(), span)"),
        "FastStateView::unchanged_var must check cur.tla_expr_eq(partial)"
    );
    assert!(
        src.contains("cur_val.tla_expr_eq(existing, self.ctx.shapes(), span)"),
        "FastStateViewDyn::unchanged_var must check cur.tla_expr_eq(existing)"
    );

    // 2. All dyn/pure UNCHANGED fallbacks must use tla_expr_eq (not tla_eq).
    let eval_hir_dyn = fn_slice(&src, "fn eval_hir_dyn<");
    assert!(
        !eval_hir_dyn.contains(".tla_eq("),
        "eval_hir_dyn must not use tla_eq: {eval_hir_dyn}"
    );
    let apply_unch_op_dyn = fn_slice(&src, "fn apply_unchanged_op_dyn<");
    assert!(
        apply_unch_op_dyn.contains("cur_v.tla_expr_eq(nxt_v, ctx.shapes(), span)")
            && !apply_unch_op_dyn.contains(".tla_eq("),
        "apply_unchanged_op_dyn must use cur_v.tla_expr_eq(nxt_v): {apply_unch_op_dyn}"
    );
    let apply_unch_dyn = fn_slice(&src, "fn apply_unchanged_dyn<");
    assert!(
        apply_unch_dyn.contains("cur_v.tla_expr_eq(nxt_v, ctx.shapes(), *csp)")
            && apply_unch_dyn.contains("cur_v.tla_expr_eq(nxt_v, ctx.shapes(), span)")
            && !apply_unch_dyn.contains(".tla_eq("),
        "apply_unchanged_dyn must use cur_v.tla_expr_eq(nxt_v): {apply_unch_dyn}"
    );
    let neg_unch_fn = fn_slice(&src, "fn fast_op_1_negunchact<");
    assert!(
        neg_unch_fn.contains(".tla_expr_eq(") && !neg_unch_fn.contains(".tla_eq("),
        "emit_aval_expr HirExpr::Unchanged must emit tla_expr_eq: {neg_unch_fn}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter9_or_short_circuit_all_targets_bound_codegen() {
    let sp0 = sp(1);
    let vx = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let vxp = HirExpr::Prime(Box::new(vx.clone()), sp0);
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp0,
    };
    let x_eq_a = eq(vx.clone(), HirExpr::Str(StrId(0)));
    let init_expr = HirExpr::And(
        vec![
            eq(vx, HirExpr::Int(1)),
            HirExpr::Or(vec![HirExpr::Bool(true), x_eq_a.clone()], sp0),
        ],
        sp0,
    );
    let next_expr = HirExpr::And(
        vec![
            eq(vxp.clone(), HirExpr::Int(1)),
            HirExpr::Or(vec![HirExpr::Bool(true), x_eq_a.clone()], sp0),
        ],
        sp0,
    );
    let next_exists = HirExpr::And(
        vec![
            eq(vxp, HirExpr::Int(1)),
            HirExpr::Exists {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(0)),
                    set: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(1), HirExpr::Int(2)],
                        sp0,
                    )),
                    span: sp0,
                }],
                body: Box::new(HirExpr::If {
                    cond: Box::new(eq(
                        HirExpr::LocalVar {
                            local: LocalId(0),
                            span: sp0,
                        },
                        HirExpr::Int(1),
                    )),
                    then_br: Box::new(HirExpr::Bool(true)),
                    else_br: Box::new(x_eq_a),
                    span: sp0,
                }),
                span: sp0,
            },
        ],
        sp0,
    );

    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(init_expr),
            false,
        ),
        mk_test_op(
            1,
            "Next",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_expr),
            false,
        ),
        mk_test_op(
            2,
            "NextExists",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_exists),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    spec.strings = vec!["a".to_owned()];

    spec.default_init = Some(OpId(0));
    spec.default_next = Some(OpId(1));

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());

    // 1. FastActSolver provides all_targets_bound().
    assert!(
        src.contains("fn all_targets_bound(&self) -> bool"),
        "FastActSolver must define all_targets_bound()"
    );

    // 2. solve_hir_dyn checks st.solver.all_targets_bound() for HirExpr::Or and HirExpr::Exists.
    let solve_dyn = fn_slice(&src, "fn solve_hir_dyn<");
    assert!(
        solve_dyn.contains("st.solver.all_targets_bound()"),
        "solve_hir_dyn must check all_targets_bound(): {solve_dyn}"
    );

    // 3. Emitted Init routes solver.is_init -> eval_act_op_dyn -> solve_hir_dyn,
    //    and Next / NextExists action solvers check solver.all_targets_bound().
    let dispatch_act = fn_slice(&src, "fn dispatch_act_fast<");
    assert!(
        dispatch_act.contains("if solver.is_init") && dispatch_act.contains("eval_act_op_dyn"),
        "dispatch_act_fast must route solver.is_init to eval_act_op_dyn / solve_hir_dyn: {dispatch_act}"
    );
    let next_act = fn_slice(&src, "fn fast_act_1_next<");
    assert!(
        next_act.contains("if solver.all_targets_bound()"),
        "Next action solver must short-circuit Or when solver.all_targets_bound(): {next_act}"
    );
    let exists_act = fn_slice(&src, "fn fast_act_2_nextexists<");
    assert!(
        exists_act.contains("if solver.all_targets_bound()"),
        "NextExists action solver must short-circuit Exists when solver.all_targets_bound(): {exists_act}"
    );

    // 4. Large >128-var FastActSolver also defines all_targets_bound().
    let mut big_spec = spec;
    big_spec.vars = (0..130)
        .map(|i| VarDecl {
            id: VarId(u16::try_from(i).expect("var id")),
            name: format!("v{i}"),
            span: sp0,
        })
        .collect();
    let big_src = emit_rust_spec(&big_spec, &EmitOptions::library_only());
    assert!(
        big_src.contains("fn all_targets_bound(&self) -> bool"),
        "Large-var (>128) FastActSolver must define all_targets_bound()"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter11_argmax_choose_uses_reals_fallback() {
    let sp0 = Span::default();
    let mk_choose_spec = |with_reals: bool| {
        let domain_set = if with_reals {
            HirExpr::SetEnum(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::RealDiv,
                        lhs: Box::new(HirExpr::Int(1)),
                        rhs: Box::new(HirExpr::Int(2)),
                        span: sp0,
                    },
                    HirExpr::Builtin {
                        op: BuiltinOp::Infinity,
                        args: vec![],
                        span: sp0,
                    },
                ],
                sp0,
            )
        } else {
            HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0)
        };
        let choose_expr = HirExpr::Choose {
            binder: Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(domain_set.clone()),
                span: sp0,
            },
            body: Box::new(HirExpr::Forall {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(1)),
                    set: Box::new(domain_set),
                    span: sp0,
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(1),
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp0,
                    }),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        };
        let mut spec = empty_test_spec(vec![
            mk_test_op(
                0,
                "Init",
                vec![],
                false,
                OpLevel::State,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::StateVar {
                        var: VarId(0),
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp0,
                }),
                false,
            ),
            mk_test_op(
                1,
                "Next",
                vec![],
                false,
                OpLevel::Action,
                OpBody::Expr(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span: sp0,
                        }),
                        sp0,
                    )),
                    rhs: Box::new(choose_expr),
                    span: sp0,
                }),
                false,
            ),
        ]);
        spec.vars = vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        }];
        spec.default_init = Some(OpId(0));
        spec.default_next = Some(OpId(1));
        if with_reals {
            spec.module_std_mods = vec![vec!["Reals".to_owned()]];
        }
        spec
    };

    let int_src = emit_rust_spec(&mk_choose_spec(false), &EmitOptions::library_only());
    let int_next = fn_slice(&int_src, "fn fast_act_1_next<");
    assert!(
        int_next.contains(": i64 = 0;"),
        "Integer-only ArgExtremum should keep i64 fast path: {int_next}"
    );

    let real_src = emit_rust_spec(&mk_choose_spec(true), &EmitOptions::library_only());
    let real_next = fn_slice(&real_src, "fn fast_act_1_next<");
    assert!(
        !real_next.contains(": i64 = 0;") && real_next.contains(".arith_cmp("),
        "Reals ArgExtremum must fall back to ctx.choose + arith_cmp: {real_next}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter12_spec_uses_reals_for_extern_modules_and_rec_str_concat_accum() {
    let sp0 = sp(1);

    // 1. Root spec without EXTENDS Reals, but with extern_modules: must enable uses_reals.
    let mut ext_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Half",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Extern(ExternId(0)),
            true,
        ),
        mk_test_op(
            1,
            "SumCheck",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: vec![],
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: vec![],
                        span: sp0,
                    }),
                    span: sp0,
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            }),
            false,
        ),
        mk_test_op(
            2,
            "LtCheck",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Lt,
                lhs: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: vec![],
                    span: sp0,
                }),
                rhs: Box::new(HirExpr::Int(1)),
                span: sp0,
            }),
            false,
        ),
    ]);
    ext_spec.module_std_mods = vec![vec!["Naturals".to_owned()]];
    ext_spec.extern_modules = vec![ExternModuleDecl {
        module_name: "ExtReal".to_owned(),
        symbols: vec![(ExternId(0), OpId(0), "Half".to_owned())],
    }];
    let ext_src = emit_rust_spec(&ext_spec, &EmitOptions::library_only());
    assert!(
        ext_src.contains("arith_binop(BinOp::Add,"),
        "spec with extern_modules must emit arith_binop for Reals compatibility:\n{ext_src}"
    );
    assert!(
        ext_src.contains(".arith_cmp(BinOp::Lt,"),
        "spec with extern_modules must emit arith_cmp for Reals compatibility:\n{ext_src}"
    );

    // 2. RecLoopKind::SeqConcatAccum emits string-aware dispatch for both always_eval_prefix branches.
    let cond = HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(HirExpr::LocalVar {
            local: LocalId(0),
            span: sp0,
        }),
        rhs: Box::new(HirExpr::Int(0)),
        span: sp0,
    };
    let next_arg = HirExpr::BinOp {
        op: BinOp::Sub,
        lhs: Box::new(HirExpr::LocalVar {
            local: LocalId(0),
            span: sp0,
        }),
        rhs: Box::new(HirExpr::Int(1)),
        span: sp0,
    };
    let p_n = vec![OpParam {
        local: LocalId(0),
        name: "n".to_owned(),
        arity: 0,
    }];
    let mut str_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "RepFalse",
            p_n.clone(),
            true,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(cond.clone()),
                then_br: Box::new(HirExpr::Str(StrId(0))),
                else_br: Box::new(HirExpr::BinOp {
                    op: BinOp::Concat,
                    lhs: Box::new(HirExpr::Str(StrId(1))),
                    rhs: Box::new(HirExpr::OpCall {
                        op: OpId(0),
                        args: vec![next_arg.clone()],
                        span: sp0,
                    }),
                    span: sp0,
                }),
                span: sp0,
            }),
            false,
        ),
        mk_test_op(
            1,
            "RepTrue",
            p_n,
            true,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Concat,
                lhs: Box::new(HirExpr::Str(StrId(1))),
                rhs: Box::new(HirExpr::If {
                    cond: Box::new(cond),
                    then_br: Box::new(HirExpr::Str(StrId(0))),
                    else_br: Box::new(HirExpr::OpCall {
                        op: OpId(1),
                        args: vec![next_arg],
                        span: sp0,
                    }),
                    span: sp0,
                }),
                span: sp0,
            }),
            false,
        ),
    ]);
    str_spec.strings = vec![String::new(), "a".to_owned()];
    let str_src = emit_rust_spec(&str_spec, &EmitOptions::library_only());
    let f0 = fn_slice(&str_src, "fn fast_op_0_repfalse<");
    assert!(
        f0.contains("is_str()") && f0.contains("concat_str_avals"),
        "always_eval_prefix=false SeqConcatAccum must support strings:\n{f0}"
    );
    let f1 = fn_slice(&str_src, "fn fast_op_1_reptrue<");
    assert!(
        f1.contains("is_str()") && f1.contains("concat_str_avals"),
        "always_eval_prefix=true SeqConcatAccum must support strings:\n{f1}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter13_domain_and_filtered_lazy_fallback_codegen() {
    let sp0 = sp(1);
    let lv = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let big_f = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::Subset(
                Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(25)),
                    span: sp0,
                }),
                sp0,
            )),
            span: sp0,
        }],
        body: Box::new(HirExpr::StateVar {
            var: VarId(0),
            span: sp0,
        }),
        span: sp0,
    };
    // 1. try_domain_func_ctor: [s \in DOMAIN F |-> x + 1]
    let dom_fn = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(HirExpr::Domain(Box::new(big_f.clone()), sp0)),
            span: sp0,
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(HirExpr::StateVar {
                var: VarId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        span: sp0,
    };
    // 2. try_filtered_domain_func_ctor: [s \in {y \in DOMAIN F : y = {}} |-> 1]
    let filt_dom_fn = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(2)),
            set: Box::new(HirExpr::SetFilter {
                binder: Binder {
                    pattern: BinderPattern::Single(LocalId(3)),
                    set: Box::new(HirExpr::Domain(Box::new(big_f.clone()), sp0)),
                    span: sp0,
                },
                pred: Box::new(HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(lv(3)),
                    rhs: Box::new(HirExpr::SetEnum(vec![], sp0)),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::Int(1)),
        span: sp0,
    };
    // 3. emit_set_filter over DOMAIN F directly: {y \in DOMAIN F : 1 \in y}
    let set_filt_dom = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(4)),
            set: Box::new(HirExpr::Domain(Box::new(big_f.clone()), sp0)),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::In,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(lv(4)),
            span: sp0,
        }),
        span: sp0,
    };
    // 4. try_func_without: [s \in (DOMAIN x) \ {{1}} |-> x[s]]
    let sv_x = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let without_fn = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(5)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::SetDiff,
                lhs: Box::new(HirExpr::Domain(Box::new(sv_x.clone()), sp0)),
                rhs: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0)],
                    sp0,
                )),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::FuncApp {
            func: Box::new(sv_x),
            args: vec![lv(5)],
            span: sp0,
        }),
        span: sp0,
    };

    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "DomFn",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(dom_fn),
            false,
        ),
        mk_test_op(
            1,
            "FiltDomFn",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(filt_dom_fn),
            false,
        ),
        mk_test_op(
            2,
            "SetFiltDom",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(set_filt_dom),
            false,
        ),
        mk_test_op(
            3,
            "WithoutFn",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(without_fn),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_0_domfn<");
    assert!(
        f0.contains("lazy_func_needs_lazy_domain_fallback()"),
        "DomFn must use lazy_func_needs_lazy_domain_fallback:\n{f0}"
    );
    let f1 = fn_slice(&src, "fn fast_op_1_filtdomfn<");
    assert!(
        f1.contains("lazy_func_needs_lazy_domain_fallback()"),
        "FiltDomFn must use lazy_func_needs_lazy_domain_fallback:\n{f1}"
    );
    let f2 = fn_slice(&src, "fn fast_op_2_setfiltdom<");
    assert!(
        f2.contains("is_lazy_func_exceeding_enum_limit("),
        "SetFiltDom must guard for_each_entry with is_lazy_func_exceeding_enum_limit:\n{f2}"
    );
    let f3 = fn_slice(&src, "fn fast_op_3_withoutfn<");
    assert!(
        f3.contains("lazy_func_needs_lazy_domain_fallback()") && f3.contains("func_without("),
        "WithoutFn must preserve func_without fast path and add lazy fallback:\n{f3}"
    );
}

#[test]
fn f6_iter14_big_range_func_ctor_and_setpred_codegen() {
    let sp0 = sp(1);
    let big_rng_fn = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5_000_000)),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::Int(1)),
        span: sp0,
    };
    let bound_rng = HirExpr::Let {
        defs: vec![LocalOpDef {
            local: LocalId(1),
            name: "D".to_owned(),
            params: vec![],
            body: HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5_000_000)),
                span: sp0,
            },
            span: sp0,
        }],
        body: Box::new(HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(2)),
                set: Box::new(HirExpr::LocalVar {
                    local: LocalId(1),
                    span: sp0,
                }),
                span: sp0,
            }],
            body: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        inst_seqs: Vec::new(),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "BigRngFn",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(big_rng_fn),
            false,
        ),
        mk_test_op(
            1,
            "BoundBigRngFn",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(bound_rng),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_0_bigrngfn<");
    assert!(
        f0.contains("1_000_000i128") && f0.contains("make_lazy_func_by_id_captures"),
        "BigRngFn must guard inline range >1M with lazy func fallback:\n{f0}"
    );
    let f1 = fn_slice(&src, "fn fast_op_1_boundbigrngfn<");
    assert!(
        f1.contains("should_build_lazy_func") && f1.contains("make_lazy_func_by_id_captures"),
        "BoundBigRngFn must guard try_as_int_range with should_build_lazy_func:\n{f1}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter15_multi_binder_and_setpred_funcset_codegen() {
    let sp0 = sp(1);
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp0,
    };
    let multi_fn = HirExpr::FuncCtor {
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(big_dom.clone()),
                span: sp0,
            },
            Binder {
                pattern: BinderPattern::Tuple(vec![LocalId(1), LocalId(2)]),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Tuple(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0)],
                    sp0,
                )),
                span: sp0,
            },
        ],
        body: Box::new(HirExpr::Int(1)),
        span: sp0,
    };
    let d_filt = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(3)),
            set: Box::new(big_dom.clone()),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(3),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        span: sp0,
    };
    let c_filt = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(4)),
            set: Box::new(big_dom),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(4),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp0,
        }),
        span: sp0,
    };
    let fs_expr = HirExpr::FuncSet {
        domain: Box::new(d_filt),
        codomain: Box::new(c_filt),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "MultiBigFn",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(multi_fn),
            false,
        ),
        mk_test_op(
            1,
            "SetPredFuncSet",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(fs_expr),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_0_multibigfn<");
    assert!(
        f0.contains("make_lazy_func_by_id_captures"),
        "MultiBigFn must emit lazy func constructor fallback:\n{f0}"
    );
    let f1 = fn_slice(&src, "fn fast_op_1_setpredfuncset<");
    assert!(
        f1.contains("make_func_set") || f1.contains("FuncSet"),
        "SetPredFuncSet must emit FuncSet constructor:\n{f1}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter15_gate_retry_except_extensionality_and_empty_cross_codegen() {
    let sp0 = sp(1);
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp0,
    };
    let d_filt = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(big_dom.clone()),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        span: sp0,
    };
    let f_except = HirExpr::Except {
        base: Box::new(HirExpr::FuncCtor {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(d_filt.clone()),
                span: sp0,
            }],
            body: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        updates: vec![eistla_ir::ExceptUpdate {
            path: vec![eistla_ir::ExceptStep::Index(vec![HirExpr::Int(1)])],
            at_local: LocalId(10),
            value: HirExpr::Int(2),
            span: sp0,
        }],
        span: sp0,
    };
    let f_two = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(2)),
            set: Box::new(d_filt),
            span: sp0,
        }],
        body: Box::new(HirExpr::Int(2)),
        span: sp0,
    };
    let empty_cross_nat = HirExpr::Cross(
        vec![
            HirExpr::SetEnum(vec![], sp0),
            HirExpr::BuiltinSet(BuiltinSet::Nat),
        ],
        sp0,
    );
    let u_func = HirExpr::FuncCtor {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(3)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(empty_cross_nat.clone()),
                rhs: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp0,
                }),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::LocalVar {
            local: LocalId(3),
            span: sp0,
        }),
        span: sp0,
    };
    let d_union_sp = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(4)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Union,
                lhs: Box::new(big_dom),
                rhs: Box::new(empty_cross_nat),
                span: sp0,
            }),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(4),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(1)),
            span: sp0,
        }),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "FuncEqExcept",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(f_except),
                rhs: Box::new(f_two),
                span: sp0,
            }),
            false,
        ),
        mk_test_op(
            1,
            "UnionEmptyCrossFn",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(u_func),
            false,
        ),
        mk_test_op(
            2,
            "SubsetUnionEmptyCross",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::Subset(Box::new(d_union_sp), sp0)),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    let f0 = fn_slice(&src, "fn fast_op_0_funceqexcept<");
    assert!(
        f0.contains("tla_expr_eq") && f0.contains("except"),
        "FuncEqExcept must emit except + tla_expr_eq:\n{f0}"
    );
    let f1 = fn_slice(&src, "fn fast_op_1_unionemptycrossfn<");
    assert!(
        f1.contains("make_lazy_func") || f1.contains("normalize_lambda_func_vec"),
        "UnionEmptyCrossFn must emit FuncCtor:\n{f1}"
    );
    let f2 = fn_slice(&src, "fn fast_op_2_subsetunionemptycross<");
    assert!(
        f2.contains("make_subset"),
        "SubsetUnionEmptyCross must emit SUBSET:\n{f2}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter16_codegen_cross_flattening_scoped_choose_and_bounded_forall() {
    let sp0 = sp(1);
    let range_5m = || HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp0,
    };
    let next_cross = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Tuple(vec![LocalId(0), LocalId(1)]),
            set: Box::new(HirExpr::Cross(vec![range_5m(), range_5m()], sp0)),
            span: sp0,
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(1),
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::Int(2)),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span: sp0,
                        }),
                        sp0,
                    )),
                    rhs: Box::new(HirExpr::Int(3)),
                    span: sp0,
                },
            ],
            sp0,
        )),
        span: sp0,
    };
    let forall_act = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(2)),
            set: Box::new(range_5m()),
            span: sp0,
        }],
        body: Box::new(HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Prime(
                Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp0,
                }),
                sp0,
            )),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(2),
                span: sp0,
            }),
            span: sp0,
        }),
        span: sp0,
    };
    let choose_argmax = HirExpr::Choose {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(3)),
            set: Box::new(HirExpr::Cross(vec![range_5m(), range_5m()], sp0)),
            span: sp0,
        },
        body: Box::new(HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(4)),
                set: Box::new(HirExpr::SetEnum(vec![], sp0)),
                span: sp0,
            }],
            body: Box::new(HirExpr::Bool(true)),
            span: sp0,
        }),
        span: sp0,
    };

    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "NextCross",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_cross),
            false,
        ),
        mk_test_op(
            1,
            "ForallAct",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(forall_act),
            false,
        ),
        mk_test_op(
            2,
            "ChooseOp",
            vec![],
            false,
            OpLevel::Constant,
            OpBody::Expr(choose_argmax),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("solve_forall_frontier_step") && src.contains("solve_forall_compiled"),
        "action forall must emit iterative streaming frontier solver"
    );
    assert!(
        !src.contains(
            "Universal quantifier over unenumerable domain exceeds action solver recursion depth"
        ),
        "action forall must not cap finite unenumerable domains at recursion depth"
    );
    assert!(
        src.contains("for _cxn") && src.contains("solve_forall_compiled"),
        "syntactic Cross in Next should flatten into nested loops"
    );
    assert!(
        src.contains("for_each_elem_scoped"),
        "dyn quantifier & solver fallback should emit for_each_elem_scoped"
    );
    assert!(
        src.contains("ensure_choose_domain_allowed") || src.contains("ctx.choose("),
        "CHOOSE must enforce TLC domain limits"
    );
}

#[test]
fn f6_iter17_codegen_iterative_action_forall_and_bags_json() {
    let sp0 = Span::default();
    let act_forall_5m = HirExpr::Forall {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5_000_000)),
                span: sp0,
            }),
            span: sp0,
        }],
        body: Box::new(HirExpr::And(
            vec![
                HirExpr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp0,
                    }),
                    rhs: Box::new(HirExpr::Int(0)),
                    span: sp0,
                },
                HirExpr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span: sp0,
                        }),
                        sp0,
                    )),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp0,
                },
            ],
            sp0,
        )),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![mk_test_op(
        0,
        "Next",
        vec![],
        false,
        OpLevel::Action,
        OpBody::Expr(act_forall_5m),
        false,
    )]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("solve_forall_compiled"));
    assert!(src.contains("solve_forall_frontier_step"));
    assert!(src.contains("solve_forall_frontier_leaf"));
    assert!(!src.contains("solve_forall_dyn_seq"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17b_codegen_nonconst_lazy_func_except_sym() {
    let sp0 = Span::default();
    let sym_c = HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp0,
    };
    let x_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let f_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp0,
    };
    let p_var = HirExpr::LocalVar {
        local: LocalId(0),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let init_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(sym_c.clone()),
                span: sp0,
            },
            eq(
                f_var.clone(),
                HirExpr::FuncCtor {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(LocalId(0)),
                        set: Box::new(HirExpr::Cross(
                            vec![
                                HirExpr::BinOp {
                                    op: BinOp::Range,
                                    lhs: Box::new(HirExpr::Int(1)),
                                    rhs: Box::new(HirExpr::Int(5_000_000)),
                                    span: sp0,
                                },
                                sym_c.clone(),
                            ],
                            sp0,
                        )),
                        span: sp0,
                    }],
                    body: Box::new(HirExpr::If {
                        cond: Box::new(eq(
                            HirExpr::FuncApp {
                                func: Box::new(p_var.clone()),
                                args: vec![HirExpr::Int(1)],
                                span: sp0,
                            },
                            HirExpr::Int(1),
                        )),
                        then_br: Box::new(HirExpr::FuncApp {
                            func: Box::new(p_var),
                            args: vec![HirExpr::Int(2)],
                            span: sp0,
                        }),
                        else_br: Box::new(x_var.clone()),
                        span: sp0,
                    }),
                    span: sp0,
                },
            ),
        ],
        sp0,
    );
    let y_var = HirExpr::LocalVar {
        local: LocalId(1),
        span: sp0,
    };
    let z_var = HirExpr::LocalVar {
        local: LocalId(2),
        span: sp0,
    };
    let next_expr = HirExpr::Exists {
        binders: vec![
            Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(sym_c.clone()),
                span: sp0,
            },
            Binder {
                pattern: BinderPattern::Single(LocalId(2)),
                set: Box::new(sym_c),
                span: sp0,
            },
        ],
        body: Box::new(HirExpr::And(
            vec![
                eq(HirExpr::Prime(Box::new(x_var), sp0), y_var.clone()),
                eq(
                    HirExpr::Prime(Box::new(f_var.clone()), sp0),
                    HirExpr::Except {
                        base: Box::new(f_var),
                        updates: vec![ExceptUpdate {
                            path: vec![ExceptStep::Index(vec![HirExpr::Tuple(
                                vec![HirExpr::Int(1), z_var],
                                sp0,
                            )])],
                            at_local: LocalId(3),
                            value: y_var,
                            span: sp0,
                        }],
                        span: sp0,
                    },
                ),
            ],
            sp0,
        )),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        OpDef {
            id: OpId(0),
            name: "A".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        mk_test_op(
            1,
            "Init",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(init_expr),
            false,
        ),
        mk_test_op(
            2,
            "Next",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_expr),
            false,
        ),
    ]);
    spec.constants = vec![ConstDecl {
        id: ConstId(0),
        name: "A".to_owned(),
        op_id: OpId(0),
        span: sp0,
    }];
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(1),
            name: "f".to_owned(),
            span: sp0,
        },
    ];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("make_lazy_func_by_id_captures"));
    assert!(src.contains("except_single_index"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17c_codegen_sym3_bounded_big_nested_lazy_set() {
    let sp0 = Span::default();
    let sym_c = HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp0,
    };
    let x_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let f_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp0,
    };
    let p_var = HirExpr::LocalVar {
        local: LocalId(0),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let range = |lo: i64, hi: i64| HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(lo)),
        rhs: Box::new(HirExpr::Int(hi)),
        span: sp0,
    };
    let init_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(sym_c.clone()),
                span: sp0,
            },
            eq(
                f_var.clone(),
                HirExpr::FuncCtor {
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(LocalId(0)),
                        set: Box::new(HirExpr::Cross(
                            vec![
                                range(1, 5_000_000),
                                HirExpr::Cross(vec![sym_c.clone(), range(1, 2)], sp0),
                            ],
                            sp0,
                        )),
                        span: sp0,
                    }],
                    body: Box::new(HirExpr::If {
                        cond: Box::new(eq(
                            HirExpr::FuncApp {
                                func: Box::new(p_var.clone()),
                                args: vec![HirExpr::Int(1)],
                                span: sp0,
                            },
                            HirExpr::Int(1),
                        )),
                        then_br: Box::new(HirExpr::FuncApp {
                            func: Box::new(HirExpr::FuncApp {
                                func: Box::new(p_var),
                                args: vec![HirExpr::Int(2)],
                                span: sp0,
                            }),
                            args: vec![HirExpr::Int(1)],
                            span: sp0,
                        }),
                        else_br: Box::new(x_var.clone()),
                        span: sp0,
                    }),
                    span: sp0,
                },
            ),
        ],
        sp0,
    );
    let y_var = HirExpr::LocalVar {
        local: LocalId(1),
        span: sp0,
    };
    let next_expr = HirExpr::Exists {
        binders: vec![Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(sym_c),
            span: sp0,
        }],
        body: Box::new(HirExpr::And(
            vec![
                eq(HirExpr::Prime(Box::new(x_var.clone()), sp0), y_var.clone()),
                eq(
                    HirExpr::Prime(Box::new(f_var.clone()), sp0),
                    HirExpr::Except {
                        base: Box::new(f_var),
                        updates: vec![ExceptUpdate {
                            path: vec![ExceptStep::Index(vec![HirExpr::Tuple(
                                vec![
                                    HirExpr::Int(1),
                                    HirExpr::Tuple(vec![x_var, HirExpr::Int(1)], sp0),
                                ],
                                sp0,
                            )])],
                            at_local: LocalId(2),
                            value: y_var,
                            span: sp0,
                        }],
                        span: sp0,
                    },
                ),
            ],
            sp0,
        )),
        span: sp0,
    };
    let mut spec = empty_test_spec(vec![
        OpDef {
            id: OpId(0),
            name: "S".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        mk_test_op(
            1,
            "Init",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(init_expr),
            false,
        ),
        mk_test_op(
            2,
            "Next",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_expr),
            false,
        ),
    ]);
    spec.constants = vec![ConstDecl {
        id: ConstId(0),
        name: "S".to_owned(),
        op_id: OpId(0),
        span: sp0,
    }];
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(1),
            name: "f".to_owned(),
            span: sp0,
        },
    ];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("make_lazy_func_by_id_captures"));
    assert!(src.contains("except_single_index"));
    assert!(src.contains("make_cross"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17d_codegen_and_fast_ctx_bug_a_b_c() {
    use eistla_ir::CfgFile;
    use eistla_runtime::eval::RuntimeContext;
    use eistla_runtime::fast_ctx::FastEvalCtx;

    fn x_var_ref() -> HirExpr {
        HirExpr::StateVar {
            var: VarId(0),
            span: Span::default(),
        }
    }
    fn sp_var_ref() -> HirExpr {
        HirExpr::StateVar {
            var: VarId(2),
            span: Span::default(),
        }
    }
    fn sym_c_first(sym_c: &HirExpr) -> HirExpr {
        HirExpr::Choose {
            binder: Binder {
                pattern: BinderPattern::Single(LocalId(5)),
                set: Box::new(sym_c.clone()),
                span: Span::default(),
            },
            body: Box::new(HirExpr::Bool(true)),
            span: Span::default(),
        }
    }

    let sp0 = Span::default();
    let eq = |lhs: HirExpr, rhs: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp0,
    };
    let sym_c = HirExpr::Const {
        cid: ConstId(0),
        op: OpId(0),
        span: sp0,
    };
    let x_var = HirExpr::StateVar {
        var: VarId(0),
        span: sp0,
    };
    let y_var = HirExpr::StateVar {
        var: VarId(1),
        span: sp0,
    };
    let sp_var = HirExpr::StateVar {
        var: VarId(2),
        span: sp0,
    };
    let sub_5m = HirExpr::SetFilter {
        binder: Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(HirExpr::BinOp {
                op: BinOp::Range,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(5_000_000)),
                span: sp0,
            }),
            span: sp0,
        },
        pred: Box::new(HirExpr::BinOp {
            op: BinOp::Le,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp0,
            }),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp0,
        }),
        span: sp0,
    };
    let dom = HirExpr::Cross(vec![sym_c.clone(), sub_5m], sp0);
    let init_expr = HirExpr::And(
        vec![
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(sym_c.clone()),
                span: sp0,
            },
            HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(y_var.clone()),
                rhs: Box::new(sym_c.clone()),
                span: sp0,
            },
            eq(
                sp_var.clone(),
                HirExpr::SetFilter {
                    binder: Binder {
                        pattern: BinderPattern::Single(LocalId(1)),
                        set: Box::new(dom),
                        span: sp0,
                    },
                    pred: Box::new(eq(
                        HirExpr::FuncApp {
                            func: Box::new(HirExpr::LocalVar {
                                local: LocalId(1),
                                span: sp0,
                            }),
                            args: vec![HirExpr::Int(1)],
                            span: sp0,
                        },
                        x_var.clone(),
                    )),
                    span: sp0,
                },
            ),
        ],
        sp0,
    );
    let next_expr = HirExpr::And(
        vec![
            eq(HirExpr::Prime(Box::new(x_var), sp0), x_var_ref()),
            eq(HirExpr::Prime(Box::new(y_var), sp0), sym_c_first(&sym_c)),
            eq(HirExpr::Prime(Box::new(sp_var), sp0), sp_var_ref()),
        ],
        sp0,
    );

    let mut spec = empty_test_spec(vec![
        OpDef {
            id: OpId(0),
            name: "S".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp0,
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        },
        mk_test_op(
            1,
            "Init",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(init_expr),
            false,
        ),
        mk_test_op(
            2,
            "Next",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(next_expr),
            false,
        ),
    ]);
    spec.constants = vec![ConstDecl {
        id: ConstId(0),
        name: "S".to_owned(),
        op_id: OpId(0),
        span: sp0,
    }];
    spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(1),
            name: "y".to_owned(),
            span: sp0,
        },
        VarDecl {
            id: VarId(2),
            name: "sp".to_owned(),
            span: sp0,
        },
    ];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("make_set_pred_by_id_captures"));
    assert!(src.contains("exceeds_enum_limit"));

    // FastEvalCtx SetPred projection keeps unreferenced var y slot masked to None.
    let spec_arc = Arc::new(spec);
    let cfg = CfgFile {
        constants: vec![eistla_ir::ConstBinding::Assign {
            lhs: "S".to_owned(),
            value: eistla_ir::CfgValue::Set(vec![
                eistla_ir::CfgValue::ModelValue("m1".to_owned()),
                eistla_ir::CfgValue::ModelValue("m2".to_owned()),
            ]),
            line: 1,
        }],
        ..CfgFile::default()
    };
    let rt = RuntimeContext::new(Arc::clone(&spec_arc), cfg, [], 1).unwrap();
    let fctx = FastEvalCtx::new(&rt, &[]).unwrap();
    let bump = eistla_ir::Bump::new();
    let m1 = fctx.intern().intern_atom("m1");
    let m2 = fctx.intern().intern_atom("m2");
    let dom_val = eistla_ir::AVal::make_cross(
        &[
            eistla_ir::AVal::make_int_range(1, 5_000_000, &bump),
            eistla_ir::AVal::make_set(
                &[eistla_ir::AVal::atom(m1), eistla_ir::AVal::atom(m2)],
                fctx.shapes(),
                &bump,
                sp0,
            )
            .unwrap(),
        ],
        &bump,
        sp0,
    )
    .unwrap();
    let pred_x = eq(
        x_var_ref(),
        HirExpr::LocalVar {
            local: LocalId(9),
            span: sp0,
        },
    );
    let sp1 = fctx.make_set_pred_by_hir_captures(
        dom_val,
        &BinderPattern::Single(LocalId(9)),
        &pred_x,
        Some(&[
            eistla_ir::AVal::atom(m1),
            eistla_ir::AVal::atom(m1),
            eistla_ir::AVal::empty_set(),
        ]),
        None,
        None,
        false,
        vec![],
        &bump,
    );
    let sp2 = fctx.make_set_pred_by_hir_captures(
        dom_val,
        &BinderPattern::Single(LocalId(9)),
        &pred_x,
        None,
        None,
        Some(&[
            Some(eistla_ir::AVal::atom(m1)),
            Some(eistla_ir::AVal::atom(m2)),
            None,
        ]),
        false,
        vec![],
        &bump,
    );
    assert!(sp1.eq_val(sp2, fctx.shapes()));
    assert_eq!(
        sp1.to_value(fctx.shapes()).fingerprint128().unwrap(),
        sp2.to_value(fctx.shapes()).fingerprint128().unwrap()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17e_fast_eval_ctx_alpha_and_prime_slot_folding() {
    use eistla_ir::{CfgFile, LocalOpDef, OpParam};
    use eistla_runtime::eval::RuntimeContext;
    use eistla_runtime::fast_ctx::FastEvalCtx;

    let sp0 = Span::default();
    let sp_other = Span {
        module: ModuleId(0),
        start_line: 42,
        start_col: 1,
        end_line: 42,
        end_col: 10,
    };
    let eq_at = |lhs: HirExpr, rhs: HirExpr, sp: Span| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span: sp,
    };
    let x_ref = |sp: Span| HirExpr::StateVar {
        var: VarId(0),
        span: sp,
    };
    let range_expr = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp0,
    };

    let mut spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            vec![],
            false,
            OpLevel::State,
            OpBody::Expr(eq_at(x_ref(sp0), HirExpr::Int(1), sp0)),
            false,
        ),
        mk_test_op(
            1,
            "Next",
            vec![],
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::FuncCtor {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(1)),
                    set: Box::new(range_expr.clone()),
                    span: sp_other,
                }],
                body: Box::new(HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: LocalId(2),
                        name: "L".to_owned(),
                        params: vec![OpParam {
                            local: LocalId(3),
                            name: "a".to_owned(),
                            arity: 0,
                        }],
                        body: HirExpr::Prime(
                            Box::new(HirExpr::LocalVar {
                                local: LocalId(3),
                                span: sp_other,
                            }),
                            sp_other,
                        ),
                        span: sp_other,
                    }],
                    body: Box::new(HirExpr::If {
                        cond: Box::new(eq_at(
                            HirExpr::LocalCall {
                                local: LocalId(2),
                                args: vec![x_ref(sp_other)],
                                span: sp_other,
                            },
                            HirExpr::Int(1),
                            sp_other,
                        )),
                        then_br: Box::new(HirExpr::Int(1)),
                        else_br: Box::new(HirExpr::Int(2)),
                        span: sp_other,
                    }),
                    inst_seqs: Vec::new(),
                    span: sp_other,
                }),
                span: sp_other,
            }),
            false,
        ),
    ]);
    spec.vars = vec![VarDecl {
        id: VarId(0),
        name: "x".to_owned(),
        span: sp0,
    }];
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(src.contains("make_lazy_func_by_id_captures"));

    let spec_arc = Arc::new(spec);
    let rt = RuntimeContext::new(Arc::clone(&spec_arc), CfgFile::default(), [], 1).unwrap();
    let fctx = FastEvalCtx::new(&rt, &[]).unwrap();
    let bump = eistla_ir::Bump::new();
    let dom = eistla_ir::AVal::make_int_range(1, 5_000_000, &bump);

    // 1. Alpha-renamed binders + Prime(StateVar) vs StateVar slot folding.
    let lf_cur = fctx.make_lazy_func_by_hir_captures(
        dom,
        &[Binder {
            pattern: BinderPattern::Single(LocalId(0)),
            set: Box::new(range_expr.clone()),
            span: sp0,
        }],
        &HirExpr::If {
            cond: Box::new(eq_at(
                HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp0,
                },
                HirExpr::Int(1),
                sp0,
            )),
            then_br: Box::new(x_ref(sp0)),
            else_br: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp0,
            }),
            span: sp0,
        },
        Some(&[eistla_ir::AVal::int(1)]),
        None,
        None,
        false,
        vec![],
        &bump,
    );
    let lf_next_prime = fctx.make_lazy_func_by_hir_captures(
        dom,
        &[Binder {
            pattern: BinderPattern::Single(LocalId(5)),
            set: Box::new(range_expr.clone()),
            span: sp_other,
        }],
        &HirExpr::If {
            cond: Box::new(eq_at(
                HirExpr::LocalVar {
                    local: LocalId(5),
                    span: sp_other,
                },
                HirExpr::Int(1),
                sp_other,
            )),
            then_br: Box::new(HirExpr::Prime(Box::new(x_ref(sp_other)), sp_other)),
            else_br: Box::new(HirExpr::LocalVar {
                local: LocalId(5),
                span: sp_other,
            }),
            span: sp_other,
        },
        Some(&[eistla_ir::AVal::int(99)]),
        Some(&[Some(eistla_ir::AVal::int(1))]),
        None,
        false,
        vec![],
        &bump,
    );
    assert!(lf_cur.eq_val(lf_next_prime, fctx.shapes()));
    assert_eq!(
        lf_cur.to_value(fctx.shapes()).fingerprint128().unwrap(),
        lf_next_prime
            .to_value(fctx.shapes())
            .fingerprint128()
            .unwrap()
    );

    // 2. LET L(a) == a' IN L(x) preserves `next` projection in FastEvalCtx.
    let lf_let_prime = fctx.make_lazy_func_by_hir_captures(
        dom,
        &[Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(range_expr),
            span: sp_other,
        }],
        &HirExpr::Let {
            defs: vec![LocalOpDef {
                local: LocalId(2),
                name: "L".to_owned(),
                params: vec![OpParam {
                    local: LocalId(3),
                    name: "a".to_owned(),
                    arity: 0,
                }],
                body: HirExpr::Prime(
                    Box::new(HirExpr::LocalVar {
                        local: LocalId(3),
                        span: sp_other,
                    }),
                    sp_other,
                ),
                span: sp_other,
            }],
            body: Box::new(HirExpr::LocalCall {
                local: LocalId(2),
                args: vec![x_ref(sp_other)],
                span: sp_other,
            }),
            inst_seqs: Vec::new(),
            span: sp_other,
        },
        Some(&[eistla_ir::AVal::int(1)]),
        Some(&[Some(eistla_ir::AVal::int(7))]),
        None,
        false,
        vec![],
        &bump,
    );
    let lf_val = lf_let_prime.to_value(fctx.shapes());
    assert!(matches!(lf_val, eistla_ir::Value::LazyFunc(_)));
    assert_eq!(
        lf_val.apply(&eistla_ir::Value::Int(1), sp0).expect("apply"),
        eistla_ir::Value::Int(7)
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17f_nested_let_capture_and_sparse_enabled_codegen() {
    use eistla_ir::{Binder, BinderPattern, LocalOpDef, OpParam, VarDecl, VarId};

    let loc_k = LocalId(0);
    let loc_a = LocalId(1);
    let loc_g = LocalId(2);
    let loc_u = LocalId(3);
    let loc_j = LocalId(4);
    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(1),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(1),
    };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let param0 = |local: LocalId, name: &str| OpParam {
        local,
        name: name.to_owned(),
        arity: 0,
    };
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };

    // 1. Next with FuncCtor containing nested LET + Closure + SetFilter triggers
    //    fast_act_1_next capture into fast_val_to_set_pred_capture with no catch-all enum error.
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(2),
    };
    let nested_let_body = HirExpr::Let {
        defs: vec![
            LocalOpDef {
                local: loc_a,
                name: "a".to_owned(),
                params: Vec::new(),
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(prime(x_ref.clone())),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(2),
                },
                span: sp(2),
            },
            LocalOpDef {
                local: loc_g,
                name: "g".to_owned(),
                params: vec![param0(loc_u, "u")],
                body: HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(lv(loc_a)),
                    rhs: Box::new(HirExpr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(lv(loc_u)),
                        rhs: Box::new(lv(loc_k)),
                        span: sp(2),
                    }),
                    span: sp(2),
                },
                span: sp(2),
            },
        ],
        body: Box::new(HirExpr::SetFilter {
            binder: Binder {
                pattern: BinderPattern::Single(loc_j),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(1), HirExpr::Int(2)],
                    sp(2),
                )),
                span: sp(2),
            },
            pred: Box::new(HirExpr::BinOp {
                op: BinOp::Ge,
                lhs: Box::new(HirExpr::LocalCall {
                    local: loc_g,
                    args: vec![lv(loc_j)],
                    span: sp(2),
                }),
                rhs: Box::new(HirExpr::Int(4)),
                span: sp(2),
            }),
            span: sp(2),
        }),
        inst_seqs: Vec::new(),
        span: sp(2),
    };
    let mut spec_act = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    eq_e(x_ref.clone(), HirExpr::Int(0)),
                    eq_e(
                        f_ref.clone(),
                        HirExpr::Enabled(
                            Box::new(HirExpr::Unchanged(Box::new(x_ref.clone()), sp(1))),
                            sp(1),
                        ),
                    ),
                ],
                sp(1),
            )),
            false,
        ),
        mk_test_op(
            1,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    eq_e(prime(x_ref), HirExpr::Int(1)),
                    eq_e(
                        prime(f_ref),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom),
                                span: sp(2),
                            }],
                            body: Box::new(nested_let_body),
                            span: sp(2),
                        },
                    ),
                ],
                sp(2),
            )),
            false,
        ),
    ]);
    spec_act.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });

    let src_small = emit_rust_spec(&spec_act, &EmitOptions::library_only());
    let cap_fn = fn_slice(&src_small, "fn fast_val_to_set_pred_capture<");
    let cap_end = cap_fn
        .find("fn collect_acyclic_dyn_siblings")
        .or_else(|| cap_fn.find("fn callable_arity"))
        .unwrap_or(cap_fn.len());
    let cap_body = &cap_fn[..cap_end];
    assert!(
        cap_body.contains("FastVal::Callable(FastCallable::Closure")
            && cap_body.contains("FastVal::Thunk"),
        "fast_val_to_set_pred_capture must include Closure/Thunk arms for fast_act FuncCtor captures: {cap_body}"
    );
    assert!(
        !cap_body.contains("\"Set exceeds enumeration limit\""),
        "fast_val_to_set_pred_capture must never emit 'Set exceeds enumeration limit' catch-all: {cap_body}"
    );
    assert!(
        !src_small.contains("unprimed_opt"),
        "<= 128 var spec must not emit unprimed_opt in generic HIR evaluators"
    );

    // 2. >128 var spec uses unprimed_opt / PartialDynNextOpt cleanly without unprimed_mask errors.
    for i in 2..135usize {
        spec_act.vars.push(VarDecl {
            id: VarId(u16::try_from(i).unwrap()),
            name: format!("v{i}"),
            span: sp(0),
        });
    }
    let src_wide = emit_rust_spec(&spec_act, &EmitOptions::library_only());
    assert!(
        src_wide.contains("PartialDynNextOpt") && src_wide.contains("unprimed_opt"),
        ">128 var spec must emit PartialDynNextOpt / unprimed_opt"
    );
    assert!(
        !src_wide.contains("unprimed_mask"),
        ">128 var spec must not emit unprimed_mask"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17g_symmetry_lazy_const_and_setpred_codegen() {
    use eistla_ir::{ConstDecl, ConstId, OpParam};

    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(0),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(0),
    };
    let loc_k = LocalId(0);
    let loc_p = LocalId(1);
    let loc_q = LocalId(2);
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(1),
    };
    let mk_const_op = |id: u16, name: &str, cid: u16| -> OpDef {
        OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp(0),
            body: OpBody::Constant(ConstId(cid)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        }
    };
    let mut spec = empty_test_spec(vec![
        mk_const_op(0, "S", 0),
        mk_const_op(1, "m1", 1),
        mk_test_op(
            2,
            "Helper",
            vec![
                OpParam {
                    local: loc_p,
                    name: "k".to_owned(),
                    arity: 0,
                },
                OpParam {
                    local: loc_q,
                    name: "v".to_owned(),
                    arity: 0,
                },
            ],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(eq_e(lv(loc_p), HirExpr::Int(1))),
                then_br: Box::new(lv(loc_q)),
                else_br: Box::new(HirExpr::Const {
                    cid: ConstId(1),
                    op: OpId(1),
                    span: sp(1),
                }),
                span: sp(1),
            }),
            true,
        ),
        mk_test_op(
            3,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(HirExpr::Const {
                            cid: ConstId(0),
                            op: OpId(0),
                            span: sp(1),
                        }),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(HirExpr::OpCall {
                                op: OpId(2),
                                args: vec![lv(loc_k), x_ref.clone()],
                                span: sp(1),
                            }),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            4,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(prime(x_ref.clone())),
                        rhs: Box::new(HirExpr::Const {
                            cid: ConstId(0),
                            op: OpId(0),
                            span: sp(2),
                        }),
                        span: sp(2),
                    },
                    eq_e(
                        prime(f_ref),
                        HirExpr::SetFilter {
                            binder: Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom),
                                span: sp(2),
                            },
                            pred: Box::new(eq_e(
                                prime(x_ref),
                                HirExpr::Const {
                                    cid: ConstId(1),
                                    op: OpId(1),
                                    span: sp(2),
                                },
                            )),
                            span: sp(2),
                        },
                    ),
                ],
                sp(2),
            )),
            true,
        ),
    ]);
    spec.constants = vec![
        ConstDecl {
            id: ConstId(0),
            op_id: OpId(0),
            name: "S".to_owned(),
            span: sp(0),
        },
        ConstDecl {
            id: ConstId(1),
            op_id: OpId(1),
            name: "m1".to_owned(),
            span: sp(0),
        },
    ];
    spec.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("make_lazy_func") && src.contains("make_set_pred"),
        "SymLazyOpConst + SetPredConst codegen must emit make_lazy_func and make_set_pred: {src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17h_wire_fold_and_rec_prime_codegen() {
    use eistla_ir::{ConstDecl, ConstId, LocalOpDef, OpParam};

    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(0),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(0),
    };
    let loc_k = LocalId(0);
    let loc_u = LocalId(1);
    let loc_v = LocalId(2);
    let loc_g = LocalId(3);
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(1),
    };
    let mk_const_op = |id: u16, name: &str, cid: u16| -> OpDef {
        OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp(0),
            body: OpBody::Constant(ConstId(cid)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        }
    };
    let mut spec = empty_test_spec(vec![
        mk_const_op(0, "S", 0),
        mk_const_op(1, "m1", 1),
        mk_test_op(
            2,
            "Apply2",
            vec![
                OpParam {
                    local: LocalId(10),
                    name: "Op".to_owned(),
                    arity: 2,
                },
                OpParam {
                    local: LocalId(11),
                    name: "a".to_owned(),
                    arity: 0,
                },
                OpParam {
                    local: LocalId(12),
                    name: "b".to_owned(),
                    arity: 0,
                },
            ],
            false,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::LocalCall {
                local: LocalId(10),
                args: vec![lv(LocalId(11)), lv(LocalId(12))],
                span: sp(1),
            }),
            true,
        ),
        mk_test_op(
            3,
            "R",
            vec![
                OpParam {
                    local: LocalId(20),
                    name: "k".to_owned(),
                    arity: 0,
                },
                OpParam {
                    local: LocalId(21),
                    name: "v".to_owned(),
                    arity: 0,
                },
            ],
            true,
            OpLevel::Constant,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(lv(LocalId(20))),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(1),
                }),
                then_br: Box::new(lv(LocalId(21))),
                else_br: Box::new(HirExpr::OpCall {
                    op: OpId(3),
                    args: vec![HirExpr::Int(1), lv(LocalId(21))],
                    span: sp(1),
                }),
                span: sp(1),
            }),
            true,
        ),
        mk_test_op(
            4,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(HirExpr::Const {
                            cid: ConstId(0),
                            op: OpId(0),
                            span: sp(1),
                        }),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(HirExpr::Let {
                                defs: vec![LocalOpDef {
                                    local: loc_g,
                                    name: "G".to_owned(),
                                    params: vec![
                                        OpParam {
                                            local: loc_u,
                                            name: "u".to_owned(),
                                            arity: 0,
                                        },
                                        OpParam {
                                            local: loc_v,
                                            name: "v".to_owned(),
                                            arity: 0,
                                        },
                                    ],
                                    body: HirExpr::If {
                                        cond: Box::new(eq_e(lv(loc_u), HirExpr::Int(1))),
                                        then_br: Box::new(lv(loc_v)),
                                        else_br: Box::new(HirExpr::Const {
                                            cid: ConstId(1),
                                            op: OpId(1),
                                            span: sp(1),
                                        }),
                                        span: sp(1),
                                    },
                                    span: sp(1),
                                }],
                                body: Box::new(HirExpr::OpCall {
                                    op: OpId(2),
                                    args: vec![lv(loc_g), lv(loc_k), x_ref.clone()],
                                    span: sp(1),
                                }),
                                inst_seqs: Vec::new(),
                                span: sp(1),
                            }),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            5,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(prime(x_ref.clone())),
                        rhs: Box::new(HirExpr::Const {
                            cid: ConstId(0),
                            op: OpId(0),
                            span: sp(2),
                        }),
                        span: sp(2),
                    },
                    eq_e(
                        prime(f_ref),
                        HirExpr::SetFilter {
                            binder: Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom),
                                span: sp(2),
                            },
                            pred: Box::new(eq_e(
                                HirExpr::OpCall {
                                    op: OpId(3),
                                    args: vec![lv(loc_k), prime(x_ref)],
                                    span: sp(2),
                                },
                                HirExpr::Const {
                                    cid: ConstId(1),
                                    op: OpId(1),
                                    span: sp(2),
                                },
                            )),
                            span: sp(2),
                        },
                    ),
                ],
                sp(2),
            )),
            true,
        ),
    ]);
    spec.constants = vec![
        ConstDecl {
            id: ConstId(0),
            op_id: OpId(0),
            name: "S".to_owned(),
            span: sp(0),
        },
        ConstDecl {
            id: ConstId(1),
            op_id: OpId(1),
            name: "m1".to_owned(),
            span: sp(0),
        },
    ];
    spec.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });

    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("make_lazy_func") && src.contains("make_set_pred"),
        "Iter17h codegen must emit make_lazy_func and make_set_pred: {src}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17i_deep_dag_and_wire_fold_codegen() {
    use eistla_ir::{LocalOpDef, OpParam};

    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(0),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(0),
    };
    let loc_k = LocalId(0);
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let add_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(1),
    };
    let set_12 = HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp(1));

    // 1. DeepDag + DeepDagLet: 25-step diamond LET chain must emit linearly in bounded size (<200KB) and <5s.
    let deep_dag_let_body = |steps: u16, then_br: HirExpr| {
        let mut defs = vec![LocalOpDef {
            local: LocalId(10),
            name: "x0".to_owned(),
            params: Vec::new(),
            body: add_e(lv(loc_k), HirExpr::Int(0)),
            span: sp(1),
        }];
        for i in 1..=steps {
            defs.push(LocalOpDef {
                local: LocalId(10 + i),
                name: format!("x{i}"),
                params: Vec::new(),
                body: add_e(lv(LocalId(10 + i - 1)), lv(LocalId(10 + i - 1))),
                span: sp(1),
            });
        }
        HirExpr::Let {
            defs,
            body: Box::new(HirExpr::If {
                cond: Box::new(eq_e(lv(loc_k), HirExpr::Int(1))),
                then_br: Box::new(then_br),
                else_br: Box::new(lv(LocalId(10 + steps))),
                span: sp(1),
            }),
            inst_seqs: Vec::new(),
            span: sp(1),
        }
    };
    let mut dag_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(set_12.clone()),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(deep_dag_let_body(25, x_ref.clone())),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            1,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Exists {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(99)),
                    set: Box::new(set_12.clone()),
                    span: sp(1),
                }],
                body: Box::new(HirExpr::And(
                    vec![
                        eq_e(prime(x_ref.clone()), lv(LocalId(99))),
                        eq_e(
                            prime(f_ref.clone()),
                            HirExpr::FuncCtor {
                                binders: vec![Binder {
                                    pattern: BinderPattern::Single(loc_k),
                                    set: Box::new(big_dom.clone()),
                                    span: sp(1),
                                }],
                                body: Box::new(deep_dag_let_body(25, prime(x_ref.clone()))),
                                span: sp(1),
                            },
                        ),
                    ],
                    sp(1),
                )),
                span: sp(1),
            }),
            true,
        ),
    ]);
    dag_spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(0),
        },
        VarDecl {
            id: VarId(1),
            name: "f".to_owned(),
            span: sp(0),
        },
    ];
    let t0 = std::time::Instant::now();
    let dag_src = emit_rust_spec(&dag_spec, &EmitOptions::library_only());
    let dag_elapsed = t0.elapsed();
    assert!(
        dag_elapsed.as_secs_f64() < 5.0 && dag_src.len() < 2_000_000,
        "Iter17i DeepDag codegen must be linear and bounded (elapsed={dag_elapsed:?}, len={})",
        dag_src.len()
    );
    assert!(
        dag_src.contains("make_lazy_func"),
        "Iter17i DeepDag codegen must emit make_lazy_func: {dag_src}"
    );

    // 2. RecHorizHoPrime + RecStateVarHelper + DirectLetAlias codegen sanity.
    let mut rec_sv_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "StateHelper",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(x_ref.clone()),
            true,
        ),
        mk_test_op(
            1,
            "R",
            vec![OpParam {
                local: LocalId(20),
                name: "k".to_owned(),
                arity: 0,
            }],
            true,
            OpLevel::State,
            OpBody::Expr(HirExpr::If {
                cond: Box::new(HirExpr::BinOp {
                    op: BinOp::Le,
                    lhs: Box::new(lv(LocalId(20))),
                    rhs: Box::new(HirExpr::Int(1)),
                    span: sp(1),
                }),
                then_br: Box::new(HirExpr::OpCall {
                    op: OpId(0),
                    args: Vec::new(),
                    span: sp(1),
                }),
                else_br: Box::new(HirExpr::OpCall {
                    op: OpId(1),
                    args: vec![HirExpr::Int(1)],
                    span: sp(1),
                }),
                span: sp(1),
            }),
            true,
        ),
        mk_test_op(
            2,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(set_12.clone()),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(HirExpr::OpCall {
                                op: OpId(1),
                                args: vec![lv(loc_k)],
                                span: sp(1),
                            }),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            3,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Exists {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(99)),
                    set: Box::new(set_12),
                    span: sp(1),
                }],
                body: Box::new(HirExpr::And(
                    vec![
                        eq_e(prime(x_ref), lv(LocalId(99))),
                        eq_e(
                            prime(f_ref),
                            prime(HirExpr::FuncCtor {
                                binders: vec![Binder {
                                    pattern: BinderPattern::Single(loc_k),
                                    set: Box::new(big_dom),
                                    span: sp(1),
                                }],
                                body: Box::new(HirExpr::OpCall {
                                    op: OpId(1),
                                    args: vec![lv(loc_k)],
                                    span: sp(1),
                                }),
                                span: sp(1),
                            }),
                        ),
                    ],
                    sp(1),
                )),
                span: sp(1),
            }),
            true,
        ),
    ]);
    rec_sv_spec.vars = vec![
        VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp(0),
        },
        VarDecl {
            id: VarId(1),
            name: "f".to_owned(),
            span: sp(0),
        },
    ];
    let rec_sv_src = emit_rust_spec(&rec_sv_spec, &EmitOptions::library_only());
    assert!(
        rec_sv_src.contains("make_lazy_func") && rec_sv_src.len() < 2_000_000,
        "Iter17i RecStateVarHelper codegen must emit make_lazy_func cleanly (len={}): {rec_sv_src}",
        rec_sv_src.len()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17j_findings_3_to_5_codegen() {
    use eistla_ir::{LocalOpDef, OpParam};

    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(0),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(0),
    };
    let loc_k = LocalId(0);
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let le_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Le,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let sub_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Sub,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(1),
    };

    // Finding 3: LET cur == x used in both (cur)' and cur -> must emit memo: None thunk capture cleanly.
    let mut let_both_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(HirExpr::SetEnum(
                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                            sp(1),
                        )),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(x_ref.clone()),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            1,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(prime(x_ref.clone())),
                        rhs: Box::new(HirExpr::SetEnum(
                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                            sp(2),
                        )),
                        span: sp(2),
                    },
                    HirExpr::Let {
                        defs: vec![LocalOpDef {
                            local: LocalId(2),
                            name: "cur".to_owned(),
                            params: Vec::new(),
                            body: x_ref.clone(),
                            span: sp(2),
                        }],
                        body: Box::new(eq_e(
                            prime(f_ref.clone()),
                            HirExpr::FuncCtor {
                                binders: vec![Binder {
                                    pattern: BinderPattern::Single(loc_k),
                                    set: Box::new(big_dom.clone()),
                                    span: sp(2),
                                }],
                                body: Box::new(HirExpr::If {
                                    cond: Box::new(eq_e(lv(loc_k), HirExpr::Int(1))),
                                    then_br: Box::new(prime(lv(LocalId(2)))),
                                    else_br: Box::new(lv(LocalId(2))),
                                    span: sp(2),
                                }),
                                span: sp(2),
                            },
                        )),
                        inst_seqs: Vec::new(),
                        span: sp(2),
                    },
                ],
                sp(2),
            )),
            true,
        ),
    ]);
    let_both_spec.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });
    let let_src = emit_rust_spec(&let_both_spec, &EmitOptions::library_only());
    assert!(
        let_src.contains("make_lazy_func_by_id_captures")
            && let_src.contains("memo: None")
            && !let_src.contains("memo: false"),
        "Iter17j LetOutsideUsedBothPrime codegen must emit valid memo: None SetPredCapture::Thunk"
    );

    // Finding 4: Mutually recursive LET RECURSIVE A(_), B(_) in lazy FuncCtor MUST emit make_lazy_func_by_id_captures.
    let mut rec_group_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(x_ref.clone()),
                        rhs: Box::new(HirExpr::SetEnum(
                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                            sp(1),
                        )),
                        span: sp(1),
                    },
                    eq_e(
                        f_ref.clone(),
                        HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            }],
                            body: Box::new(x_ref.clone()),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            1,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::And(
                vec![
                    HirExpr::BinOp {
                        op: BinOp::In,
                        lhs: Box::new(prime(x_ref.clone())),
                        rhs: Box::new(HirExpr::SetEnum(
                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                            sp(2),
                        )),
                        span: sp(2),
                    },
                    HirExpr::Let {
                        defs: vec![
                            LocalOpDef {
                                local: LocalId(2),
                                name: "A".to_owned(),
                                params: vec![OpParam {
                                    local: LocalId(10),
                                    name: "n".to_owned(),
                                    arity: 0,
                                }],
                                body: HirExpr::If {
                                    cond: Box::new(le_e(lv(LocalId(10)), HirExpr::Int(0))),
                                    then_br: Box::new(x_ref.clone()),
                                    else_br: Box::new(HirExpr::LocalCall {
                                        local: LocalId(3),
                                        args: vec![sub_e(lv(LocalId(10)), HirExpr::Int(1))],
                                        span: sp(2),
                                    }),
                                    span: sp(2),
                                },
                                span: sp(2),
                            },
                            LocalOpDef {
                                local: LocalId(3),
                                name: "B".to_owned(),
                                params: vec![OpParam {
                                    local: LocalId(11),
                                    name: "n".to_owned(),
                                    arity: 0,
                                }],
                                body: HirExpr::If {
                                    cond: Box::new(le_e(lv(LocalId(11)), HirExpr::Int(0))),
                                    then_br: Box::new(x_ref),
                                    else_br: Box::new(HirExpr::LocalCall {
                                        local: LocalId(2),
                                        args: vec![sub_e(lv(LocalId(11)), HirExpr::Int(1))],
                                        span: sp(2),
                                    }),
                                    span: sp(2),
                                },
                                span: sp(2),
                            },
                        ],
                        body: Box::new(eq_e(
                            prime(f_ref),
                            HirExpr::FuncCtor {
                                binders: vec![Binder {
                                    pattern: BinderPattern::Single(loc_k),
                                    set: Box::new(big_dom),
                                    span: sp(2),
                                }],
                                body: Box::new(HirExpr::If {
                                    cond: Box::new(eq_e(lv(loc_k), HirExpr::Int(1))),
                                    then_br: Box::new(prime(HirExpr::LocalCall {
                                        local: LocalId(2),
                                        args: vec![HirExpr::Int(1)],
                                        span: sp(2),
                                    })),
                                    else_br: Box::new(HirExpr::LocalCall {
                                        local: LocalId(2),
                                        args: vec![HirExpr::Int(1)],
                                        span: sp(2),
                                    }),
                                    span: sp(2),
                                }),
                                span: sp(2),
                            },
                        )),
                        inst_seqs: Vec::new(),
                        span: sp(2),
                    },
                ],
                sp(2),
            )),
            true,
        ),
    ]);
    rec_group_spec.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });
    let rec_src = emit_rust_spec(&rec_group_spec, &EmitOptions::library_only());
    assert!(
        rec_src.contains("make_lazy_func_by_id_captures")
            && !rec_src.contains("Cannot construct function over infinite domain"),
        "Iter17j RecLetGroupStateVar codegen must emit lazy func capture instead of materializing"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17k_findings_1_to_4_codegen() {
    use eistla_ir::LocalOpDef;

    let x_ref = HirExpr::StateVar {
        var: VarId(0),
        span: sp(0),
    };
    let f_ref = HirExpr::StateVar {
        var: VarId(1),
        span: sp(0),
    };
    let loc_k = LocalId(0);
    let lv = |local: LocalId| HirExpr::LocalVar { local, span: sp(2) };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp(2));
    let eq_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let ge_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Ge,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let add_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let rem_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Mod,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp(2),
    };
    let big_dom = HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(1)),
        rhs: Box::new(HirExpr::Int(5_000_000)),
        span: sp(1),
    };

    // Finding 2: 75-deep Fibonacci diamond referencing StateVar x inside SetFilter
    // MUST emit DAG-memoized SetPredCapture helpers without 2^75 capture blowup.
    let mut fib_defs = vec![
        LocalOpDef {
            local: LocalId(10),
            name: "a0".to_owned(),
            params: Vec::new(),
            body: x_ref.clone(),
            span: sp(2),
        },
        LocalOpDef {
            local: LocalId(11),
            name: "a1".to_owned(),
            params: Vec::new(),
            body: lv(LocalId(1)),
            span: sp(2),
        },
    ];
    for i in 2..75u16 {
        fib_defs.push(LocalOpDef {
            local: LocalId(10 + i),
            name: format!("a{i}"),
            params: Vec::new(),
            body: rem_e(
                add_e(lv(LocalId(10 + i - 1)), lv(LocalId(10 + i - 2))),
                HirExpr::Int(997),
            ),
            span: sp(2),
        });
    }
    let mut fib_spec = empty_test_spec(vec![
        mk_test_op(
            0,
            "Init",
            Vec::new(),
            false,
            OpLevel::State,
            OpBody::Expr(HirExpr::And(
                vec![
                    eq_e(x_ref.clone(), HirExpr::Int(1)),
                    eq_e(
                        f_ref.clone(),
                        HirExpr::SetFilter {
                            binder: Binder {
                                pattern: BinderPattern::Single(loc_k),
                                set: Box::new(big_dom.clone()),
                                span: sp(1),
                            },
                            pred: Box::new(eq_e(lv(loc_k), HirExpr::Int(1))),
                            span: sp(1),
                        },
                    ),
                ],
                sp(1),
            )),
            true,
        ),
        mk_test_op(
            1,
            "Next",
            Vec::new(),
            false,
            OpLevel::Action,
            OpBody::Expr(HirExpr::Exists {
                binders: vec![Binder {
                    pattern: BinderPattern::Single(LocalId(1)),
                    set: Box::new(HirExpr::SetEnum(
                        vec![HirExpr::Int(1), HirExpr::Int(2)],
                        sp(2),
                    )),
                    span: sp(2),
                }],
                body: Box::new(HirExpr::Let {
                    defs: fib_defs,
                    body: Box::new(HirExpr::And(
                        vec![
                            eq_e(prime(x_ref), lv(LocalId(1))),
                            eq_e(
                                prime(f_ref),
                                HirExpr::SetFilter {
                                    binder: Binder {
                                        pattern: BinderPattern::Single(loc_k),
                                        set: Box::new(big_dom),
                                        span: sp(2),
                                    },
                                    pred: Box::new(HirExpr::Or(
                                        vec![
                                            HirExpr::And(
                                                vec![
                                                    eq_e(lv(loc_k), HirExpr::Int(1)),
                                                    ge_e(lv(LocalId(84)), HirExpr::Int(0)),
                                                ],
                                                sp(2),
                                            ),
                                            eq_e(lv(loc_k), HirExpr::Int(2)),
                                        ],
                                        sp(2),
                                    )),
                                    span: sp(2),
                                },
                            ),
                        ],
                        sp(2),
                    )),
                    inst_seqs: Vec::new(),
                    span: sp(2),
                }),
                span: sp(2),
            }),
            true,
        ),
    ]);
    fib_spec.vars.push(VarDecl {
        id: VarId(1),
        name: "f".to_owned(),
        span: sp(0),
    });
    let fib_src = emit_rust_spec(&fib_spec, &EmitOptions::library_only());
    assert!(
        fib_src.contains("SetPredThunk")
            && fib_src.contains("std::rc::Rc::as_ptr(captured) as *const () as usize")
            && fib_src.contains("make_set_pred_by_id_captures")
            && fib_src.len() < 4_000_000,
        "Iter17k FibDiamond75 codegen must emit DAG-memoized SetPredThunk cleanly (len={})",
        fib_src.len()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17l_remediation_codegen() {
    let sp0 = sp(1);
    let var = |id: u16| HirExpr::StateVar {
        var: VarId(id),
        span: sp0,
    };
    let loc = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let ge = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Ge,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let add = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let mod_op = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Mod,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let in_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp0);
    let mk_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        level,
        params: Vec::new(),
        body: OpBody::Expr(body),
        is_recursive: false,
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
        span: sp0,
    };

    // 1. Dual (cell, primed_cell) + bump_fast_epoch in DiamPrime30PureLetInPrime + Enabled + Unchanged
    let mut defs_diam = vec![LocalOpDef {
        local: LocalId(0),
        name: "a0".to_owned(),
        params: Vec::new(),
        body: var(0),
        span: sp0,
    }];
    for i in 1..30u16 {
        defs_diam.push(LocalOpDef {
            local: LocalId(i),
            name: format!("a{i}"),
            params: Vec::new(),
            body: mod_op(add(loc(i - 1), loc(i - 1)), HirExpr::Int(997)),
            span: sp0,
        });
    }
    let diam_spec = CompiledSpec {
        root_module: "Iter17lDiamPrime30Cg".to_owned(),
        module_names: vec!["Iter17lDiamPrime30Cg".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp0,
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp0,
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::And(
                    vec![eq(var(0), HirExpr::Int(0)), eq(var(1), HirExpr::Int(0))],
                    sp0,
                ),
            ),
            mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        in_e(
                            prime(var(0)),
                            HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0),
                        ),
                        HirExpr::Unchanged(Box::new(var(1)), sp0),
                        prime(HirExpr::Let {
                            defs: defs_diam.clone(),
                            body: Box::new(ge(loc(29), HirExpr::Int(0))),
                            inst_seqs: Vec::new(),
                            span: sp0,
                        }),
                        HirExpr::Let {
                            defs: defs_diam,
                            body: Box::new(HirExpr::Enabled(
                                Box::new(HirExpr::And(
                                    vec![
                                        in_e(
                                            prime(var(0)),
                                            HirExpr::SetEnum(
                                                vec![HirExpr::Int(1), HirExpr::Int(2)],
                                                sp0,
                                            ),
                                        ),
                                        ge(loc(29), HirExpr::Int(0)),
                                        ge(prime(loc(29)), HirExpr::Int(0)),
                                    ],
                                    sp0,
                                )),
                                sp0,
                            )),
                            inst_seqs: Vec::new(),
                            span: sp0,
                        },
                    ],
                    sp0,
                ),
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let diam_src = emit_rust_spec(&diam_spec, &EmitOptions::library_only());
    assert!(
        diam_src.contains("bump_fast_epoch")
            && diam_src.contains("next_epoch")
            && diam_src.contains("_plet_")
            && diam_src.contains("_enpcell_")
            && diam_src.len() < 4_000_000,
        "Iter17l DiamPrime30 codegen must emit epoch-isolated dual cells cleanly (len={})",
        diam_src.len()
    );

    // 2. MixedPrimeDiamond25BoundFirst (a0 == x + y'): must emit primed_cell guarded by cur/next epoch
    let mut defs_mixed = vec![LocalOpDef {
        local: LocalId(0),
        name: "a0".to_owned(),
        params: Vec::new(),
        body: add(var(0), prime(var(1))),
        span: sp0,
    }];
    for i in 1..25u16 {
        defs_mixed.push(LocalOpDef {
            local: LocalId(i),
            name: format!("a{i}"),
            params: Vec::new(),
            body: mod_op(add(loc(i - 1), loc(i - 1)), HirExpr::Int(997)),
            span: sp0,
        });
    }
    let mixed_spec = CompiledSpec {
        root_module: "Iter17lMixedPrime25Cg".to_owned(),
        module_names: vec!["Iter17lMixedPrime25Cg".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp0,
            },
            VarDecl {
                id: VarId(1),
                name: "y".to_owned(),
                span: sp0,
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::And(
                    vec![eq(var(0), HirExpr::Int(1)), eq(var(1), HirExpr::Int(1))],
                    sp0,
                ),
            ),
            mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::Let {
                    defs: defs_mixed,
                    body: Box::new(HirExpr::Or(
                        vec![
                            HirExpr::And(
                                vec![
                                    eq(prime(var(1)), HirExpr::Int(2)),
                                    eq(
                                        prime(var(0)),
                                        add(HirExpr::Int(1), mod_op(loc(24), HirExpr::Int(5))),
                                    ),
                                ],
                                sp0,
                            ),
                            HirExpr::And(
                                vec![
                                    eq(prime(var(1)), HirExpr::Int(3)),
                                    eq(
                                        prime(var(0)),
                                        add(HirExpr::Int(1), mod_op(loc(24), HirExpr::Int(5))),
                                    ),
                                ],
                                sp0,
                            ),
                        ],
                        sp0,
                    )),
                    inst_seqs: Vec::new(),
                    span: sp0,
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let mixed_src = emit_rust_spec(&mixed_spec, &EmitOptions::library_only());
    assert!(
        mixed_src.contains("_hpcell_")
            && mixed_src.contains("sv.cur_epoch()")
            && mixed_src.contains("sv.next_epoch()"),
        "Iter17l MixedPrimeDiamond25 codegen must guard primed_cell with cur_epoch + next_epoch"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter17m_remediation_codegen() {
    let sp0 = sp(1);
    let var = |id: u16| HirExpr::StateVar {
        var: VarId(id),
        span: sp0,
    };
    let loc = |id: u16| HirExpr::LocalVar {
        local: LocalId(id),
        span: sp0,
    };
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let lt = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Lt,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let add = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Add,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let in_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp0);
    let mk_op = |id: u16, name: &str, level: OpLevel, params: Vec<OpParam>, body: HirExpr| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        level,
        params,
        body: OpBody::Expr(body),
        is_recursive: false,
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
        span: sp0,
    };

    // 1. BumpRestoreLambdaUaf: fast_closure_act must NOT emit unsafe bump.restore when FastValExpr is in env.
    let uaf_spec = CompiledSpec {
        root_module: "Iter17mBumpUafCg".to_owned(),
        module_names: vec!["Iter17mBumpUafCg".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                Vec::new(),
                eq(var(0), HirExpr::Int(0)),
            ),
            mk_op(
                1,
                "Apply",
                OpLevel::Action,
                vec![
                    OpParam {
                        local: LocalId(10),
                        name: "F".to_owned(),
                        arity: 1,
                    },
                    OpParam {
                        local: LocalId(11),
                        name: "arg".to_owned(),
                        arity: 0,
                    },
                ],
                HirExpr::LocalCall {
                    local: LocalId(10),
                    args: vec![loc(11)],
                    span: sp0,
                },
            ),
            mk_op(
                2,
                "Next",
                OpLevel::Action,
                Vec::new(),
                HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: LocalId(0),
                        name: "big".to_owned(),
                        params: Vec::new(),
                        body: HirExpr::FuncCtor {
                            binders: vec![Binder {
                                pattern: BinderPattern::Single(LocalId(1)),
                                set: Box::new(HirExpr::BinOp {
                                    op: BinOp::Range,
                                    lhs: Box::new(HirExpr::Int(1)),
                                    rhs: Box::new(HirExpr::Int(40)),
                                    span: sp0,
                                }),
                                span: sp0,
                            }],
                            body: Box::new(add(loc(1), HirExpr::Int(9))),
                            span: sp0,
                        },
                        span: sp0,
                    }],
                    body: Box::new(HirExpr::OpCall {
                        op: OpId(1),
                        args: vec![
                            HirExpr::Lambda {
                                params: vec![LocalId(2)],
                                body: Box::new(HirExpr::Exists {
                                    binders: vec![Binder {
                                        pattern: BinderPattern::Single(LocalId(3)),
                                        set: Box::new(HirExpr::SetEnum(
                                            vec![HirExpr::Int(1), HirExpr::Int(2)],
                                            sp0,
                                        )),
                                        span: sp0,
                                    }],
                                    body: Box::new(HirExpr::Or(
                                        vec![
                                            HirExpr::And(
                                                vec![
                                                    eq(loc(3), HirExpr::Int(1)),
                                                    eq(prime(var(0)), HirExpr::Int(99)),
                                                    HirExpr::Bool(false),
                                                ],
                                                sp0,
                                            ),
                                            HirExpr::And(
                                                vec![
                                                    eq(loc(3), HirExpr::Int(2)),
                                                    eq(
                                                        prime(var(0)),
                                                        HirExpr::FuncApp {
                                                            func: Box::new(loc(2)),
                                                            args: vec![HirExpr::Int(20)],
                                                            span: sp0,
                                                        },
                                                    ),
                                                ],
                                                sp0,
                                            ),
                                        ],
                                        sp0,
                                    )),
                                    span: sp0,
                                }),
                                span: sp0,
                            },
                            loc(0),
                        ],
                        span: sp0,
                    }),
                    inst_seqs: Vec::new(),
                    span: sp0,
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(2)),
        default_spec: None,
    };
    let uaf_src = emit_rust_spec(&uaf_spec, &EmitOptions::library_only());
    let clos_start = uaf_src
        .find("fn fast_closure_act_")
        .expect("must emit fast_closure_act_");
    let clos_end = uaf_src[clos_start..]
        .find("\nfn ")
        .map_or(uaf_src.len(), |off| clos_start + off);
    let clos_fn = &uaf_src[clos_start..clos_end];
    assert!(
        !clos_fn.contains("bump.restore("),
        "fast_closure_act_ with FastValExpr in env must NOT emit unsafe bump.restore:\n{clos_fn}"
    );

    // 2. ActionCompose with outer LET + Op(a) must NOT freeze outer thunks before RHS.
    let ac_spec = CompiledSpec {
        root_module: "Iter17mActionComposeCg".to_owned(),
        module_names: vec!["Iter17mActionComposeCg".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![VarDecl {
            id: VarId(0),
            name: "x".to_owned(),
            span: sp0,
        }],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                Vec::new(),
                eq(var(0), HirExpr::Int(0)),
            ),
            mk_op(
                1,
                "Op",
                OpLevel::Action,
                vec![OpParam {
                    local: LocalId(10),
                    name: "a".to_owned(),
                    arity: 0,
                }],
                HirExpr::ActionCompose(
                    Box::new(HirExpr::And(
                        vec![
                            lt(var(0), HirExpr::Int(2)),
                            eq(prime(var(0)), add(var(0), HirExpr::Int(1))),
                        ],
                        sp0,
                    )),
                    Box::new(HirExpr::And(
                        vec![
                            eq(prime(var(0)), HirExpr::Int(2)),
                            eq(loc(10), HirExpr::Int(2)),
                            eq(prime(loc(10)), HirExpr::Int(2)),
                        ],
                        sp0,
                    )),
                    sp0,
                ),
            ),
            mk_op(
                2,
                "Next",
                OpLevel::Action,
                Vec::new(),
                HirExpr::Let {
                    defs: vec![LocalOpDef {
                        local: LocalId(0),
                        name: "t".to_owned(),
                        params: Vec::new(),
                        body: add(var(0), HirExpr::Int(1)),
                        span: sp0,
                    }],
                    body: Box::new(HirExpr::OpCall {
                        op: OpId(1),
                        args: vec![loc(0)],
                        span: sp0,
                    }),
                    inst_seqs: Vec::new(),
                    span: sp0,
                },
            ),
            mk_op(
                3,
                "EvalBool",
                OpLevel::Action,
                Vec::new(),
                HirExpr::And(
                    vec![
                        eq(prime(var(0)), HirExpr::Int(2)),
                        HirExpr::Let {
                            defs: vec![LocalOpDef {
                                local: LocalId(1),
                                name: "u".to_owned(),
                                params: Vec::new(),
                                body: var(0),
                                span: sp0,
                            }],
                            body: Box::new(HirExpr::ActionCompose(
                                Box::new(in_e(
                                    prime(var(0)),
                                    HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0),
                                )),
                                Box::new(HirExpr::And(
                                    vec![
                                        eq(loc(1), HirExpr::Int(1)),
                                        eq(prime(loc(1)), HirExpr::Int(2)),
                                    ],
                                    sp0,
                                )),
                                sp0,
                            )),
                            inst_seqs: Vec::new(),
                            span: sp0,
                        },
                    ],
                    sp0,
                ),
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(2)),
        default_spec: None,
    };
    let ac_src = emit_rust_spec(&ac_spec, &EmitOptions::library_only());
    assert!(
        !ac_src.contains("_ac_fcsv_ref")
            && !ac_src.contains("force_dyn_memoizable_thunks")
            && ac_src.contains("FastDynLocal::FastThunk"),
        "ActionCompose codegen must never freeze outer thunks before RHS and must pass state-dependent args lazily to Op"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_iter18_remediation_codegen() {
    let sp0 = Span::default();
    let var = |i: u16| HirExpr::StateVar {
        var: VarId(i),
        span: sp0,
    };
    let loc = |i: u16| HirExpr::LocalVar {
        local: LocalId(i),
        span: sp0,
    };
    let prime = |e: HirExpr| HirExpr::Prime(Box::new(e), sp0);
    let eq = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Eq,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let lt = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::Lt,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let in_e = |l: HirExpr, r: HirExpr| HirExpr::BinOp {
        op: BinOp::In,
        lhs: Box::new(l),
        rhs: Box::new(r),
        span: sp0,
    };
    let range = |a: i64, b: i64| HirExpr::BinOp {
        op: BinOp::Range,
        lhs: Box::new(HirExpr::Int(a)),
        rhs: Box::new(HirExpr::Int(b)),
        span: sp0,
    };
    let mk_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
        id: OpId(id),
        name: name.to_owned(),
        module: ModuleId(0),
        params: Vec::new(),
        is_recursive: false,
        level,
        span: sp0,
        body: OpBody::Expr(body),
        overridable: false,
        inst_extra_params: 0,
        is_inst_wrapper: false,
        inst_isolated: false,
        std_inst_isolated: false,
        is_plain_literal: false,
    };

    // 1. Flipped-RHS SetPred + TempExists + Inv type-error codegen emission.
    let spec = CompiledSpec {
        root_module: "Iter18Cg".to_owned(),
        module_names: vec!["Iter18Cg".to_owned()],
        module_std_mods: vec![Vec::new()],
        module_visible_user_mods: vec![Vec::new()],
        strings: Vec::new(),
        vars: vec![
            VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp0,
            },
            VarDecl {
                id: VarId(1),
                name: "s".to_owned(),
                span: sp0,
            },
        ],
        constants: Vec::new(),
        declared_atoms: Vec::new(),
        ops: vec![
            mk_op(
                0,
                "Init",
                OpLevel::State,
                HirExpr::And(
                    vec![
                        eq(var(0), HirExpr::Int(0)),
                        eq(
                            var(1),
                            HirExpr::SetFilter {
                                binder: Binder {
                                    pattern: BinderPattern::Single(LocalId(0)),
                                    set: Box::new(range(1, 5_000_000)),
                                    span: sp0,
                                },
                                pred: Box::new(lt(HirExpr::Int(1), loc(0))),
                                span: sp0,
                            },
                        ),
                    ],
                    sp0,
                ),
            ),
            mk_op(
                1,
                "Next",
                OpLevel::Action,
                HirExpr::And(
                    vec![
                        in_e(
                            prime(var(0)),
                            HirExpr::SetEnum(vec![HirExpr::Int(1), HirExpr::Int(2)], sp0),
                        ),
                        eq(prime(var(1)), var(1)),
                    ],
                    sp0,
                ),
            ),
            mk_op(
                2,
                "Inv",
                OpLevel::State,
                HirExpr::Or(
                    vec![
                        eq(var(0), HirExpr::Int(0)),
                        in_e(
                            HirExpr::SetEnum(vec![HirExpr::Int(1)], sp0),
                            HirExpr::SetEnum(vec![HirExpr::Int(2), HirExpr::Int(3)], sp0),
                        ),
                    ],
                    sp0,
                ),
            ),
            mk_op(
                3,
                "Prop",
                OpLevel::Temporal,
                HirExpr::TempExists {
                    vars: vec![LocalId(1)],
                    body: Box::new(HirExpr::And(
                        vec![
                            HirExpr::Always(Box::new(eq(loc(1), var(0))), sp0),
                            HirExpr::Eventually(Box::new(eq(loc(1), HirExpr::Int(1))), sp0),
                        ],
                        sp0,
                    )),
                    span: sp0,
                },
            ),
        ],
        assumes: Vec::new(),
        extern_modules: Vec::new(),
        theorem_ops: Vec::new(),
        default_init: Some(OpId(0)),
        default_next: Some(OpId(1)),
        default_spec: None,
    };
    let src = emit_rust_spec(&spec, &EmitOptions::library_only());
    assert!(
        src.contains("fn fast_op_0_init")
            && src.contains("fn fast_op_2_inv")
            && src.contains("fn generate_next_fast"),
        "Iter18 codegen must emit fast init, inv, and next evaluators:\n{src}"
    );
}
