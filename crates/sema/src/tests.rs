use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eistla_ir::{HirExpr, InternTable, OpBody, OpLevel};

use crate::loader::{MapModuleSource, load_module_asts_from};
use crate::{
    compile_module_graph, eval_extern_module, load_extern_ast, load_module_graph,
    lower_extern_module,
};

fn data_file(rel: &str) -> PathBuf {
    let direct = PathBuf::from(rel);
    if direct.exists() {
        return direct;
    }
    if let Ok(srcdir) = std::env::var("TEST_SRCDIR") {
        let base = PathBuf::from(&srcdir);
        if let Ok(ws) = std::env::var("TEST_WORKSPACE") {
            let p = base.join(ws).join(rel);
            if p.exists() {
                return p;
            }
        }
        for name in ["_main", "eistla+"] {
            let p = base.join(name).join(rel);
            if p.exists() {
                return p;
            }
        }
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let p = entry.path().join(rel);
                if p.exists() {
                    return p;
                }
            }
        }
        let p_ws = base.join(rel);
        if p_ws.exists() {
            return p_ws;
        }
    }
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR")
        && let Some(root) = PathBuf::from(manifest_dir).ancestors().nth(2)
    {
        let p = root.join(rel);
        if p.exists() {
            return p;
        }
    }
    panic!("Cannot locate test data file: {rel}");
}

struct TempDirGuard(PathBuf);

impl Deref for TempDirGuard {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<Path> for TempDirGuard {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDirGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("eistla_sema_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn compile_from_map(
    files: &[(&str, &str)],
    root: &str,
    extern_modules: &[&str],
) -> Result<eistla_ir::CompiledSpec, crate::SemaError> {
    let map: HashMap<String, String> = files
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let source = MapModuleSource { files: &map };
    let graph = load_module_asts_from(&source, root, extern_modules)?;
    compile_module_graph(&graph, extern_modules)
}

#[test]
fn all_examples_lower_cleanly() {
    let examples_dir = data_file("examples/DieHard.tla")
        .parent()
        .expect("examples parent")
        .to_path_buf();

    let modules = [
        "DieHard",
        "TwoPhase",
        "ConsensusTypes",
        "ConsensusBase",
        "Consensus",
        "MCConsensus",
        "StorageMini",
        "MCStorageMini",
    ];

    for name in modules {
        let spec = load_module_graph(&examples_dir, name, &[])
            .unwrap_or_else(|err| panic!("failed to lower {name}: {err}"));
        assert_eq!(spec.root_module, name);
        let var_names: HashSet<&str> = spec.vars.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(var_names.len(), spec.vars.len(), "duplicate vars in {name}");
        let const_names: HashSet<&str> = spec.constants.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            const_names.len(),
            spec.constants.len(),
            "duplicate constants in {name}"
        );
    }

    // Diamond EXTENDS + INSTANCE check on MCConsensus -> Consensus, ConsensusBase -> ConsensusTypes
    let consensus = load_module_graph(&examples_dir, "MCConsensus", &[]).expect("MCConsensus");
    assert!(consensus.default_init.is_some());
    assert!(consensus.default_next.is_some());
    assert!(consensus.default_spec.is_some());
    assert_eq!(
        consensus.op(consensus.default_init.expect("init")).level,
        OpLevel::State
    );
    assert_eq!(
        consensus.op(consensus.default_next.expect("next")).level,
        OpLevel::Action
    );
    assert_eq!(
        consensus.op(consensus.default_spec.expect("spec")).level,
        OpLevel::Temporal
    );

    // Recursive operator levels (MaxSeq is Constant, LeaderCount reads state variable `role`)
    let max_seq = consensus.find_op("MaxSeq").expect("MaxSeq");
    assert!(max_seq.is_recursive);
    assert_eq!(max_seq.level, OpLevel::Constant);
    let leader_count = consensus.find_op("LeaderCount").expect("LeaderCount");
    assert!(leader_count.is_recursive);
    assert_eq!(leader_count.level, OpLevel::State);

    let mc_storage = load_module_graph(&examples_dir, "MCStorageMini", &[]).expect("MCStorageMini");
    let chain_from = mc_storage.find_op("ChainFrom").expect("ChainFrom");
    assert!(chain_from.is_recursive);
    assert_eq!(chain_from.level, OpLevel::Constant);
}

#[test]
fn missing_module_reports_exact_tlc_error() {
    let files = [(
        "RootMod",
        "---- MODULE RootMod ----\nEXTENDS MissingMod\n====\n",
    )];
    let err = compile_from_map(&files, "RootMod", &[]).expect_err("missing EXTENDS must fail");
    assert_eq!(
        err.message,
        "Cannot find source file for module MissingMod imported in module RootMod."
    );

    let inst_files = [(
        "RootMod",
        "---- MODULE RootMod ----\nM == INSTANCE MissingInst\n====\n",
    )];
    let err_inst =
        compile_from_map(&inst_files, "RootMod", &[]).expect_err("missing INSTANCE must fail");
    assert_eq!(
        err_inst.message,
        "Cannot find source file for module MissingInst imported in module RootMod."
    );

    // Also test disk loader missing root module
    let dir = temp_dir("missing");
    let disk_err = load_module_graph(&dir, "NoSuchRoot", &[]).expect_err("missing root fails");
    assert!(disk_err.message.contains("NoSuchRoot"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cyclic_module_dependency_errors() {
    let files = [
        ("A", "---- MODULE A ----\nEXTENDS B\n====\n"),
        ("B", "---- MODULE B ----\nEXTENDS A\n====\n"),
    ];
    let err = compile_from_map(&files, "A", &[]).expect_err("cycle must fail");
    assert!(err.message.contains("Cyclic"), "unexpected error: {err}");
}

#[test]
fn instance_with_substitution_and_qualified_calls() {
    let counter = r"---- MODULE Counter ----
EXTENDS Naturals
CONSTANT Max
VARIABLE n
Init == n = 0
Step == n < Max /\ n' = n + 1
Next == Step \/ UNCHANGED n
Spec == Init /\ [][Next]_n
Inv == n <= Max
Bounded(k) == n <= k
====
";
    let mc_split = r"---- MODULE MCSplit ----
EXTENDS Naturals
Limit == 3
VARIABLE n
C == INSTANCE Counter WITH Max <- Limit
Init == C!Init
Next == C!Next
Spec == C!Spec
Inv == C!Inv
Inst(k) == INSTANCE Counter WITH Max <- k
CustomInv == Inst(5)!Inv
====
";
    let spec = compile_from_map(
        &[("Counter", counter), ("MCSplit", mc_split)],
        "MCSplit",
        &[],
    )
    .expect("MCSplit lowers cleanly");

    assert_eq!(spec.vars.len(), 1);
    assert_eq!(spec.vars[0].name, "n");
    // Counter's CONSTANT Max was substituted with Limit, so root constants should not invent a free Max
    assert!(spec.find_op("C!Spec").is_some());
    assert!(spec.find_op("C!Init").is_some());
    assert!(spec.find_op("Inst!Inv").is_some());
    assert_eq!(spec.find_op("Init").expect("Init").level, OpLevel::State);
    assert_eq!(spec.find_op("Next").expect("Next").level, OpLevel::Action);
    assert_eq!(spec.find_op("Spec").expect("Spec").level, OpLevel::Temporal);
    assert_eq!(
        spec.find_op("CustomInv").expect("CustomInv").level,
        OpLevel::State
    );
}

#[test]
fn extern_modules_and_runtime_eval_extern() {
    let eis = r#"---- MODULE MiniLog ----
EXTENDS Naturals
VARIABLE state
Init == state = "empty"
Next == state' = "full"
====
"#;
    let trace_spec = r#"---- MODULE TraceMini ----
EXTENDS Sequences, MiniLog, TraceData
Check(e, msgs) ==
    CASE e.action = "SentAck" ->
            \E a \in msgs : /\ a.type = "AER"
                           /\ a.term = e.term
                           /\ a.from = e.r
      [] OTHER -> Trace[1].kind = TraceSource /\ FaultAt = 1 /\ TraceNil = "nil"
====
"#;
    let spec = compile_from_map(
        &[("MiniLog", eis), ("TraceMini", trace_spec)],
        "TraceMini",
        &["TraceData"],
    )
    .expect("extern module lowers");

    assert_eq!(spec.extern_modules.len(), 1);
    assert_eq!(spec.extern_modules[0].module_name, "TraceData");
    let sym_names: HashSet<&str> = spec.extern_modules[0]
        .symbols
        .iter()
        .map(|(_, _, n)| n.as_str())
        .collect();
    assert!(sym_names.contains("Trace"));
    assert!(sym_names.contains("TraceSource"));
    assert!(sym_names.contains("TraceNil"));
    assert!(sym_names.contains("FaultAt"));
    assert!(
        !sym_names.contains("a"),
        "quantifier var 'a' must remain bound"
    );
    assert_eq!(sym_names.len(), 4);
    let trace_op = spec.find_op("Trace").expect("Trace extern op");
    assert!(matches!(trace_op.body, OpBody::Extern(_)));

    // Lower external module text AND file via eval_extern_module
    let trace_data_src = r#"---- MODULE TraceData ----
EXTENDS Sequences
TraceNil == "nil"
TraceSource == "sim"
Trace == << [kind |-> "sim", tag |-> "boot"] >>
====
"#;
    let seeded_strs: Vec<&str> = spec.strings.iter().map(String::as_str).collect();
    let seeded_atoms: Vec<&str> = spec.declared_atoms.iter().map(String::as_str).collect();
    let intern = InternTable::from_seeded(&seeded_strs, &seeded_atoms);
    let defs = lower_extern_module(trace_data_src, "TraceData", &spec, &intern)
        .expect("lower TraceData src");
    assert_eq!(defs.len(), 3);
    assert_eq!(defs[0].0, "TraceNil");
    assert_eq!(defs[2].0, "Trace");
    assert!(intern.lookup_str("tag").is_some(), "field name interned");
    assert!(
        intern.lookup_str("boot").is_some(),
        "string literal interned"
    );

    // Disk file helper check
    let dir = temp_dir("extern");
    let td_path = dir.join("TraceData.tla");
    std::fs::write(&td_path, trace_data_src).expect("write TraceData.tla");
    let ast = load_extern_ast(&td_path).expect("load_extern_ast");
    assert_eq!(ast.name, "TraceData");
    let disk_defs = eval_extern_module(&td_path, &spec, &intern).expect("eval_extern_module");
    assert_eq!(disk_defs.len(), 3);
    let _ = std::fs::remove_dir_all(&dir);

    // Without extern_modules, unresolved Trace fails
    let err = compile_from_map(
        &[("MiniLog", eis), ("TraceMini", trace_spec)],
        "TraceMini",
        &[],
    )
    .expect_err("missing TraceData without extern_modules");
    assert!(
        err.message
            .contains("Cannot find source file for module TraceData"),
        "unexpected error: {err}"
    );
}

#[test]
fn constant_except_at_lambda_local_recursive_and_errors() {
    let sub = r"---- MODULE Sub ----
LOCAL Secret(x) == x + 1
Public(x) == Secret(x)
====
";
    let main = r#"---- MODULE Main ----
EXTENDS Naturals, Sub
CONSTANT Cap, Nodes
VARIABLE map
ASSUME Cap > 0
RECURSIVE Fact(_)
Fact(n) == IF n <= 1 THEN 1 ELSE n * Fact(n - 1)
Update == map' = [map EXCEPT ![1] = @ + 1, ![2] = @ * 2]
UseLambda(S) == CHOOSE f \in [S -> BOOLEAN] : TRUE
UseLambdaDirect == LET Apply(F(_), x) == F(x) IN Apply(LAMBDA z : z + 1, 4)
Init == map = [n \in Nodes |-> "init"]
Next == Update /\ Fact(3) = 6 /\ Public(1) = 2 /\ UseLambdaDirect = 5
====
"#;
    let spec = compile_from_map(&[("Sub", sub), ("Main", main)], "Main", &[]).expect("Main lowers");

    // CONSTANT gets both ConstId and OpId(OpBody::Constant)
    let cap_c = spec.find_const("Cap").expect("Cap constant");
    let cap_op = spec.op(cap_c.op_id);
    assert_eq!(cap_op.body, OpBody::Constant(cap_c.id));
    assert_eq!(cap_op.level, OpLevel::Constant);

    // ASSUME captured
    assert_eq!(spec.assumes.len(), 1);

    // String pre-interning
    assert!(spec.strings.iter().any(|s| s == "init"));

    // LOCAL op hidden from importer and does not shadow non-local ops
    assert!(spec.find_op("Secret").is_none());
    assert!(spec.find_op("Public").is_some());
    let main_leaking_local = "---- MODULE MainLeak ----\nEXTENDS Sub\nBad == Secret(1)\n====\n";
    let local_err = compile_from_map(
        &[("Sub", sub), ("MainLeak", main_leaking_local)],
        "MainLeak",
        &[],
    )
    .expect_err("calling Sub LOCAL op from importer must fail");
    assert!(local_err.message.contains("Unknown operator 'Secret'"));

    let main_own_secret = "---- MODULE MainOwn ----\nEXTENDS Sub\nSecret == 99\nOk == Public(1) = 2 /\\ Secret = 99\n====\n";
    let own_spec = compile_from_map(
        &[("Sub", sub), ("MainOwn", main_own_secret)],
        "MainOwn",
        &[],
    )
    .expect("importer can define its own Secret without colliding with Sub LOCAL Secret");
    assert_eq!(
        own_spec
            .find_op("Secret")
            .expect("Main Secret")
            .params
            .len(),
        0
    );

    // EXCEPT updates each have their own distinct at_local LocalId
    let update_op = spec.find_op("Update").expect("Update op");
    if let OpBody::Expr(HirExpr::BinOp { rhs, .. }) = &update_op.body {
        if let HirExpr::Except { updates, .. } = rhs.as_ref() {
            assert_eq!(updates.len(), 2);
            assert_ne!(updates[0].at_local, updates[1].at_local);
        } else {
            panic!("expected Except RHS");
        }
    } else {
        panic!("expected BinOp in Update");
    }

    // Higher-order LAMBDA lowered cleanly
    let uld = spec.find_op("UseLambdaDirect").expect("UseLambdaDirect");
    if let OpBody::Expr(HirExpr::Let { body, .. }) = &uld.body {
        if let HirExpr::LocalCall { args, .. } = body.as_ref() {
            assert!(matches!(args[0], HirExpr::Lambda { .. }));
        } else {
            panic!("expected LocalCall");
        }
    } else {
        panic!("expected Let");
    }

    // Broken syntax and bad RECURSIVE arity rejected
    let broken = "---- MODULE Broken ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n====\n";
    let broken_err = compile_from_map(&[("Broken", &broken.replace("= 0", "="))], "Broken", &[])
        .expect_err("broken syntax fails");
    assert_ne!(broken_err.message, "");

    let bad_rec = "---- MODULE BadRec ----\nRECURSIVE F(_)\nF(a, b) == a\n====\n";
    let rec_err = compile_from_map(&[("BadRec", bad_rec)], "BadRec", &[])
        .expect_err("RECURSIVE arity mismatch fails");
    assert!(rec_err.message.contains("RECURSIVE arity mismatch"));
}

#[test]
fn box_and_angle_action_lower_by_temporal_context() {
    let src = "\
---- MODULE BoxActTest ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
TemporalBox == [][Next]_x
Spec == Init /\\ [][Next]_x
StandBox == [Next]_x
StandAngle == <<Next>>_x
TempAngle == <><<Next>>_x
====
";
    let spec =
        compile_from_map(&[("BoxActTest", src)], "BoxActTest", &[]).expect("compile BoxActTest");

    let tb = spec.find_op("TemporalBox").expect("TemporalBox");
    assert_eq!(tb.level, eistla_ir::OpLevel::Temporal);
    assert!(
        matches!(tb.body, OpBody::Expr(HirExpr::BoxAction { .. })),
        "[][Next]_x must lower directly to HirExpr::BoxAction, got {:?}",
        tb.body
    );

    let spec_op = spec.find_op("Spec").expect("Spec");
    let decomp = eistla_ir::classify_spec_formula(&spec, spec_op.id, &|id| id)
        .expect("Spec decomposition must succeed");
    assert!(matches!(decomp.next, HirExpr::OpCall { .. }));

    let sb = spec.find_op("StandBox").expect("StandBox");
    assert_eq!(sb.level, eistla_ir::OpLevel::Action);
    assert!(matches!(sb.body, OpBody::Expr(HirExpr::Or(..))));

    let sa = spec.find_op("StandAngle").expect("StandAngle");
    assert_eq!(sa.level, eistla_ir::OpLevel::Action);
    assert!(matches!(sa.body, OpBody::Expr(HirExpr::And(..))));

    let ta = spec.find_op("TempAngle").expect("TempAngle");
    assert_eq!(ta.level, eistla_ir::OpLevel::Temporal);
    assert!(matches!(ta.body, OpBody::Expr(HirExpr::Not(..))));
}

#[test]
fn param_instance_hygiene_and_higher_order_constant_lowering() {
    let sub_src = "\
---- MODULE SubParam ----
EXTENDS Naturals
CONSTANT K
VARIABLE c
RECURSIVE Fact(_)
Fact(n) == IF n <= 1 THEN 1 ELSE n * Fact(n - 1)
NextStep == c' = IF c < K THEN c + 1 ELSE 0
Next == NextStep
CheckHygiene == \\E x \\in {1, 2} : x = K
FactOfK == Fact(K)
====
";
    let main_src = "\
---- MODULE MainParam ----
EXTENDS Naturals
CONSTANT F(_)
VARIABLE x
MyF(n) == n + 10
Apply(Fn(_), v) == Fn(v)
C(k) == INSTANCE SubParam WITH K <- k, c <- x
Hyg == INSTANCE SubParam WITH K <- x, c <- x
Init == x = 0
Next == C(2)!Next
PropFact == C(3)!FactOfK
UseConstCall == F(1)
UseConstRef == Apply(F, 2)
====
";
    let spec = compile_from_map(
        &[("SubParam", sub_src), ("MainParam", main_src)],
        "MainParam",
        &[],
    )
    .expect("compile MainParam");

    // (a) Parameterized INSTANCE intra-module 0-ary call & RECURSIVE lower to OpCall (not OpRef).
    let c_next = spec.find_op("C!Next").expect("C!Next");
    assert_eq!(c_next.params.len(), 1);
    assert!(matches!(
        c_next.body,
        OpBody::Expr(HirExpr::OpCall { ref args, .. }) if args.len() == 1
    ));
    let c_fact = spec.find_op("C!Fact").expect("C!Fact");
    assert_eq!(c_fact.params.len(), 2);
    assert!(c_fact.is_recursive);

    // (b) Hyg!CheckHygiene lowers K <- x inside \\E x to StateVar(x), not quantifier LocalVar.
    let hygx = spec.vars.iter().find(|v| v.name == "x").expect("var x").id;
    let chk = spec.find_op("Hyg!CheckHygiene").expect("Hyg!CheckHygiene");
    if let OpBody::Expr(HirExpr::Exists { body, .. }) = &chk.body {
        if let HirExpr::BinOp { lhs, rhs, .. } = body.as_ref() {
            assert!(matches!(lhs.as_ref(), HirExpr::LocalVar { .. }));
            assert!(matches!(
                rhs.as_ref(),
                HirExpr::StateVar { var, .. } if *var == hygx
            ));
        } else {
            panic!("expected BinOp inside Exists, got {body:?}");
        }
    } else {
        panic!("expected Exists, got {:?}", chk.body);
    }

    // (c) Higher-order CONSTANT F(_) lowers F(1) to OpCall and bare F to OpRef.
    let f_op = spec.find_op("F").expect("F constant op");
    assert_eq!(f_op.params.len(), 1);
    let ucc = spec.find_op("UseConstCall").expect("UseConstCall");
    assert!(matches!(
        ucc.body,
        OpBody::Expr(HirExpr::OpCall { op, ref args, .. }) if op == f_op.id && args.len() == 1
    ));
    let ucr = spec.find_op("UseConstRef").expect("UseConstRef");
    assert!(matches!(
        ucr.body,
        OpBody::Expr(HirExpr::OpCall { ref args, .. })
            if matches!(args.first(), Some(HirExpr::OpRef { op, .. }) if *op == f_op.id)
    ));
}

#[test]
fn nested_param_instance_forwarding() {
    let leaf_src = "\
---- MODULE LeafInst ----
EXTENDS Naturals
CONSTANT A
Val == A + 1
UseVal == Val + 2
====
";
    let mid_src = "\
---- MODULE MidInst ----
EXTENDS Naturals
CONSTANT B
L == INSTANCE LeafInst WITH A <- B
UseMid == L!UseVal + 3
====
";
    let top_src = "\
---- MODULE TopInst ----
EXTENDS Naturals
Outer(k) == INSTANCE MidInst WITH B <- k
TopUse == Outer(5)!UseMid
TopDeep == Outer(5)!L!UseVal
====
";
    let spec = compile_from_map(
        &[
            ("LeafInst", leaf_src),
            ("MidInst", mid_src),
            ("TopInst", top_src),
        ],
        "TopInst",
        &[],
    )
    .expect("compile TopInst");

    let top_use = spec.find_op("TopUse").expect("TopUse");
    let outer_use_mid = spec.find_op("Outer!UseMid").expect("Outer!UseMid");
    assert!(matches!(
        top_use.body,
        OpBody::Expr(HirExpr::OpCall { op, ref args, .. }) if op == outer_use_mid.id && args.len() == 1
    ));
    let outer_use_val = spec.find_op("Outer!L!UseVal").expect("Outer!L!UseVal");
    assert_eq!(outer_use_val.params.len(), 1);
    assert!(
        matches!(
            outer_use_mid.body,
            OpBody::Expr(HirExpr::BinOp {
                op: eistla_ir::BinOp::Add,
                ref lhs,
                ..
            }) if matches!(
                lhs.as_ref(),
                HirExpr::OpCall { op, args, .. } if *op == outer_use_val.id && args.len() == 1
            )
        ),
        "Outer!UseMid must forward outer implicit parameter into L!UseVal: {:?}",
        outer_use_mid.body
    );
    let top_deep = spec.find_op("TopDeep").expect("TopDeep");
    assert!(matches!(
        top_deep.body,
        OpBody::Expr(HirExpr::OpCall { op, ref args, .. }) if op == outer_use_val.id && args.len() == 1
    ));
}

#[test]
fn implicit_param_instance_forwarding_and_arity_check() {
    let sub_src = "\
---- MODULE SubMod ----
EXTENDS Naturals
CONSTANT Base, F(_)
Val == Base + F(Base)
====
";
    let main_src = "\
---- MODULE MainMod ----
EXTENDS Naturals
CONSTANT H(_)
Inst(Base) == INSTANCE SubMod WITH F <- H
Use == Inst(3)!Val
====
";
    let spec = compile_from_map(
        &[("SubMod", sub_src), ("MainMod", main_src)],
        "MainMod",
        &[],
    )
    .expect("compile MainMod with implicit Base <- Base forwarding");
    let use_op = spec.find_op("Use").expect("Use");
    let inst_val = spec.find_op("Inst!Val").expect("Inst!Val");
    assert_eq!(inst_val.params.len(), 1);
    assert!(matches!(
        use_op.body,
        OpBody::Expr(HirExpr::OpCall { op, ref args, .. }) if op == inst_val.id && args.len() == 1
    ));

    let bad_arity_src = "\
---- MODULE BadArityMod ----
Inst(Base(_)) == INSTANCE SubMod WITH F <- Base
Use == TRUE
====
";
    let err = compile_from_map(
        &[("SubMod", sub_src), ("BadArityMod", bad_arity_src)],
        "BadArityMod",
        &[],
    )
    .expect_err("arity mismatch for implicit INSTANCE param must be rejected");
    assert!(
        err.message
            .contains("Arity mismatch for implicit parameter 'Base'"),
        "unexpected error: {}",
        err.message
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn instance_with_shadowing_higher_order_and_chained_calls() {
    // 1. Implicit parameter of instantiated module must NOT shadow outer symbol in WITH RHS,
    // while explicit param on INSTANCE LHS (CParam(k)) in a separate module without top-level k
    // still scopes normally.
    let leaf_src = "\
---- MODULE LeafShadow ----
CONSTANT k, m
Val == <<k, m>>
====
";
    let main_implicit_src = "\
---- MODULE MainShadowImplicit ----
k == 99
C == INSTANCE LeafShadow WITH m <- k
UseImplicit == C!Val
====
";
    let spec_implicit = compile_from_map(
        &[
            ("LeafShadow", leaf_src),
            ("MainShadowImplicit", main_implicit_src),
        ],
        "MainShadowImplicit",
        &[],
    )
    .expect("compile MainShadowImplicit");
    let main_k = spec_implicit.find_op("k").expect("MainShadowImplicit!k").id;
    let c_val = spec_implicit.find_op("C!Val").expect("C!Val");
    let OpBody::Expr(HirExpr::Tuple(c_elems, _)) = &c_val.body else {
        panic!("expected Tuple in C!Val, got {:?}", c_val.body);
    };
    assert!(
        matches!(
            c_elems.as_slice(),
            [
                HirExpr::OpCall { op: op0, args: a0, .. },
                HirExpr::OpCall { op: op1, args: a1, .. },
            ] if *op0 == main_k && a0.is_empty() && *op1 == main_k && a1.is_empty()
        ),
        "C!Val must resolve both k and m to MainShadowImplicit!k: {c_elems:?}"
    );

    let main_explicit_src = "\
---- MODULE MainShadowExplicit ----
CParam(k) == INSTANCE LeafShadow WITH k <- 99, m <- k
UseExplicit == CParam(5)!Val
====
";
    let spec_explicit = compile_from_map(
        &[
            ("LeafShadow", leaf_src),
            ("MainShadowExplicit", main_explicit_src),
        ],
        "MainShadowExplicit",
        &[],
    )
    .expect("compile MainShadowExplicit");
    let c_param_val = spec_explicit.find_op("CParam!Val").expect("CParam!Val");
    assert_eq!(
        c_param_val.params.len(),
        1,
        "explicit param k must remain the sole parameter of CParam!Val"
    );
    let param_k = c_param_val.params[0].local;
    let OpBody::Expr(HirExpr::Tuple(explicit_elems, _)) = &c_param_val.body else {
        panic!("expected Tuple in CParam!Val, got {:?}", c_param_val.body);
    };
    assert!(
        matches!(
            explicit_elems.as_slice(),
            [HirExpr::Int(99), HirExpr::LocalVar { local, .. }] if *local == param_k
        ),
        "WITH k <- 99, m <- k on CParam(k) must yield <<99, param_k>>: {explicit_elems:?}"
    );

    // 2. Higher-order INSTANCE parameter: C(F(_)) == INSTANCE SubHO WITH G <- F
    let sub_ho_src = "\
---- MODULE SubHO ----
CONSTANT G(_)
LocalApp(H(_), z) == H(z)
Val == G(41)
CallG(z) == G(z)
ApplyLocal(v) == LocalApp(G, v)
====
";
    let main_ho_src = "\
---- MODULE MainHO ----
PlusOne(z) == z + 1
Apply(H(_), v) == H(v)
C(F(_)) == INSTANCE SubHO WITH G <- F
CNamed == INSTANCE SubHO WITH G <- PlusOne
UseVal == C(PlusOne)!Val
UseCallG == C(PlusOne)!CallG(41)
UseApplyLocal == C(PlusOne)!ApplyLocal(41)
UseNamedAsHO == Apply(CNamed!CallG, 41)
====
";
    let spec_ho = compile_from_map(
        &[("SubHO", sub_ho_src), ("MainHO", main_ho_src)],
        "MainHO",
        &[],
    )
    .expect("compile MainHO");
    let plus_one_id = spec_ho.find_op("PlusOne").expect("PlusOne").id;
    let c_val_id = spec_ho.find_op("C!Val").expect("C!Val").id;
    let use_val = spec_ho.find_op("UseVal").expect("UseVal");
    assert!(
        matches!(
            use_val.body,
            OpBody::Expr(HirExpr::OpCall { op, ref args, .. })
                if op == c_val_id
                    && matches!(args.as_slice(), [HirExpr::OpRef { op: ho_op, .. }] if *ho_op == plus_one_id)
        ),
        "C(PlusOne)!Val must forward PlusOne OpRef, got {:?}",
        use_val.body
    );
    let c_call_g_id = spec_ho.find_op("C!CallG").expect("C!CallG").id;
    let use_call_g = spec_ho.find_op("UseCallG").expect("UseCallG");
    assert!(
        matches!(
            use_call_g.body,
            OpBody::Expr(HirExpr::OpCall { op, ref args, .. })
                if op == c_call_g_id
                    && matches!(
                        args.as_slice(),
                        [HirExpr::OpRef { op: ho_op, .. }, HirExpr::Int(41)] if *ho_op == plus_one_id
                    )
        ),
        "C(PlusOne)!CallG(41) must call C!CallG(PlusOne, 41), got {:?}",
        use_call_g.body
    );
    let c_apply_local_id = spec_ho.find_op("C!ApplyLocal").expect("C!ApplyLocal").id;
    let use_apply_local = spec_ho.find_op("UseApplyLocal").expect("UseApplyLocal");
    assert!(
        matches!(
            use_apply_local.body,
            OpBody::Expr(HirExpr::OpCall { op, ref args, .. })
                if op == c_apply_local_id
                    && matches!(
                        args.as_slice(),
                        [HirExpr::OpRef { op: ho_op, .. }, HirExpr::Int(41)] if *ho_op == plus_one_id
                    )
        ),
        "C(PlusOne)!ApplyLocal(41) must call C!ApplyLocal(PlusOne, 41), got {:?}",
        use_apply_local.body
    );
    let use_named_as_ho = spec_ho.find_op("UseNamedAsHO").expect("UseNamedAsHO");
    let apply_id = spec_ho.find_op("Apply").expect("Apply").id;
    let cnamed_call_g_id = spec_ho.find_op("CNamed!CallG").expect("CNamed!CallG").id;
    assert!(
        matches!(
            use_named_as_ho.body,
            OpBody::Expr(HirExpr::OpCall { op, ref args, .. })
                if op == apply_id
                    && matches!(
                        args.as_slice(),
                        [HirExpr::OpRef { op: ho_op, .. }, HirExpr::Int(41)] if *ho_op == cnamed_call_g_id
                    )
        ),
        "Apply(CNamed!CallG, 41) must pass CNamed!CallG OpRef, got {:?}",
        use_named_as_ho.body
    );
    let bad_const_src = "\
---- MODULE BadConstAccess ----
PlusOne(z) == z + 1
C(F(_)) == INSTANCE SubHO WITH G <- F
Bad == C(PlusOne)!G(41)
====
";
    let bad_const_err = compile_from_map(
        &[("SubHO", sub_ho_src), ("BadConstAccess", bad_const_src)],
        "BadConstAccess",
        &[],
    )
    .expect_err("instantiated module CONSTANTs must not be exported via M!Name");
    assert!(
        bad_const_err.message.contains("not found in instance"),
        "expected non-exported CONSTANT error, got: {}",
        bad_const_err.message
    );

    // 3. Chained parameterized instances: Outer(5)!L(1)!Val and Outer(5)!UseMid
    let inner_src = "\
---- MODULE InnerChain ----
CONSTANT a
Val == a + 10
UseVal == Val
====
";
    let mid_src = "\
---- MODULE MidChain ----
EXTENDS Integers
CONSTANT b
L(x) == INSTANCE InnerChain WITH a <- b + x
UseMid == L(1)!UseVal
====
";
    let top_src = "\
---- MODULE TopChain ----
EXTENDS Integers
Outer(y) == INSTANCE MidChain WITH b <- y * 2
Direct == Outer(5)!L(1)!Val
ViaMid == Outer(5)!UseMid
====
";
    let spec_chain = compile_from_map(
        &[
            ("InnerChain", inner_src),
            ("MidChain", mid_src),
            ("TopChain", top_src),
        ],
        "TopChain",
        &[],
    )
    .expect("compile TopChain");
    let direct = spec_chain.find_op("Direct").expect("Direct");
    let chained_val = spec_chain.find_op("Outer!L!Val").expect("Outer!L!Val").id;
    assert!(
        matches!(
            direct.body,
            OpBody::Expr(HirExpr::OpCall { op, ref args, .. })
                if op == chained_val && args.len() == 2
        ),
        "Outer(5)!L(1)!Val must call Outer!L!Val with [1, 5], got {:?}",
        direct.body
    );

    // 4. Nested parameterized INSTANCE lexical scoping (inner L(k) must not capture Outer(k)).
    let lex_leaf_src = "\
---- MODULE LexLeaf ----
CONSTANT m
Val == m
====
";
    let lex_mid_src = "\
---- MODULE LexMid ----
CONSTANT a
L(k) == INSTANCE LexLeaf WITH m <- a
====
";
    let lex_main_src = "\
---- MODULE LexMain ----
Outer(k) == INSTANCE LexMid WITH a <- k
Check == Outer(10)!L(99)!Val
====
";
    let lex_spec = compile_from_map(
        &[
            ("LexLeaf", lex_leaf_src),
            ("LexMid", lex_mid_src),
            ("LexMain", lex_main_src),
        ],
        "LexMain",
        &[],
    )
    .expect("compile LexMain");
    let lex_val = lex_spec.find_op("Outer!L!Val").expect("Outer!L!Val");
    assert_eq!(lex_val.params.len(), 2);
    assert!(
        matches!(
            lex_val.body,
            OpBody::Expr(HirExpr::LocalVar { local, .. }) if local == lex_val.params[0].local
        ),
        "Outer!L!Val must resolve m <- a <- Outer.k (params[0]), got {:?}",
        lex_val.body
    );

    // 5. Unfulfilled RECURSIVE in INSTANCEd module rejected like SANY.
    let rec_sub_src = "\
---- MODULE RecMissingSub ----
RECURSIVE R(_)
Ok == TRUE
====
";
    let rec_main_src = "\
---- MODULE RecMissingMain ----
S == INSTANCE RecMissingSub
Use == S!Ok
====
";
    let rec_err = compile_from_map(
        &[
            ("RecMissingSub", rec_sub_src),
            ("RecMissingMain", rec_main_src),
        ],
        "RecMissingMain",
        &[],
    )
    .expect_err("unfulfilled RECURSIVE in INSTANCE must be rejected");
    assert!(
        rec_err
            .message
            .contains("declared in RECURSIVE statement but not defined"),
        "unexpected error: {}",
        rec_err.message
    );

    // 6. INSTANCE parameter shadowing module-level VARIABLE rejected like SANY.
    let var_sub_src = "\
---- MODULE VarShadowSub ----
VARIABLE v
Ok == v = 0
====
";
    let var_main_src = "\
---- MODULE VarShadowMain ----
VARIABLE v
D(v) == INSTANCE VarShadowSub
Use == TRUE
====
";
    let var_err = compile_from_map(
        &[
            ("VarShadowSub", var_sub_src),
            ("VarShadowMain", var_main_src),
        ],
        "VarShadowMain",
        &[],
    )
    .expect_err("INSTANCE param shadowing VARIABLE must be rejected");
    assert!(
        var_err.message.contains("Multiply-defined symbol 'v'"),
        "unexpected error: {}",
        var_err.message
    );

    // 7. Interleaved LET RECURSIVE definitions reordered into topological SCC order.
    let let_rec_src = "\
---- MODULE InterleavedLetRec ----
EXTENDS Integers
Case1 == LET RECURSIVE Even(_), Odd(_)
             Even(n) == IF n = 0 THEN TRUE ELSE Odd(n - 1)
             x0 == Even(4)
             Odd(n) == IF n = 0 THEN FALSE ELSE Even(n - 1)
         IN x0
Case2 == LET RECURSIVE Even(_), Odd(_)
             Even(n) == IF n = 0 THEN TRUE ELSE Odd(n - 1)
             k == 1
             Odd(n) == IF n = 0 THEN FALSE ELSE Even(n - k)
         IN Even(4)
====
";
    let interleaved_spec = compile_from_map(
        &[("InterleavedLetRec", let_rec_src)],
        "InterleavedLetRec",
        &[],
    )
    .expect("compile InterleavedLetRec");
    let OpBody::Expr(HirExpr::Let { defs: defs1, .. }) =
        &interleaved_spec.find_op("Case1").expect("Case1").body
    else {
        panic!("expected Let in Case1");
    };
    let names1: Vec<&str> = defs1.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names1, vec!["Even", "Odd", "x0"]);
    let OpBody::Expr(HirExpr::Let { defs: defs2, .. }) =
        &interleaved_spec.find_op("Case2").expect("Case2").body
    else {
        panic!("expected Let in Case2");
    };
    let names2: Vec<&str> = defs2.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names2, vec!["k", "Even", "Odd"]);

    // Case 3: mutual 0-ary `x0` in the same SCC is sorted after parameterized siblings.
    let case3_src = "\
---- MODULE Case3SccOrder ----
EXTENDS Integers
Case3 == LET RECURSIVE Even(_), x0, Odd(_)
             x0 == Even(2)
             Even(n) == IF n = 0 THEN 10 ELSE Odd(n - 1)
             Odd(n) == IF n = 0 THEN x0 ELSE Even(n - 1)
         IN Odd(1)
====
";
    let case3_spec = compile_from_map(&[("Case3SccOrder", case3_src)], "Case3SccOrder", &[])
        .expect("compile Case3SccOrder");
    let OpBody::Expr(HirExpr::Let { defs: defs3, .. }) =
        &case3_spec.find_op("Case3").expect("Case3").body
    else {
        panic!("expected Let in Case3");
    };
    let names3: Vec<&str> = defs3.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names3, vec!["Even", "Odd", "x0"]);

    // 8. Outer INSTANCE param does not shadow target module local op or CONSTANT WITH binding,
    // while still remaining visible in parent `WITH k <- k + 1` RHS expressions.
    let leaf_src = "\
---- MODULE InstScopeLeaf ----
CONSTANT m
Val == m
====
";
    let mid_local_src = "\
---- MODULE InstScopeMidLocal ----
CONSTANT a
k == 777
L == INSTANCE InstScopeLeaf WITH m <- k
LPlus == L!Val + a
====
";
    let mid_const_src = "\
---- MODULE InstScopeMidConst ----
EXTENDS Integers
CONSTANT a, k
L == INSTANCE InstScopeLeaf WITH m <- k
Use == L!Val + a
====
";
    let scope_main_src = "\
---- MODULE InstScopeMain ----
EXTENDS Integers
OuterLocal(k) == INSTANCE InstScopeMidLocal WITH a <- 0
OuterConst(k) == INSTANCE InstScopeMidConst WITH a <- 0, k <- 777
OuterPass(k) == INSTANCE InstScopeMidConst WITH a <- 0, k <- k + 1
Ok == OuterLocal(10)!L!Val = 777
OkConst == OuterConst(10)!L!Val = 777
OkPass == OuterPass(10)!L!Val = 11
====
";
    let scope_spec = compile_from_map(
        &[
            ("InstScopeLeaf", leaf_src),
            ("InstScopeMidLocal", mid_local_src),
            ("InstScopeMidConst", mid_const_src),
            ("InstScopeMain", scope_main_src),
        ],
        "InstScopeMain",
        &[],
    )
    .expect("compile InstScopeMain");
    for (op_name, expected) in [("Ok", 777_i64), ("OkConst", 777_i64), ("OkPass", 11_i64)] {
        let cur_expr_root = match &scope_spec.find_op(op_name).unwrap().body {
            OpBody::Expr(HirExpr::BinOp { lhs, .. }) => lhs.as_ref(),
            other => panic!("unexpected body for {op_name}: {other:?}"),
        };
        // Follow OpCall chain inside lowered spec to verify literal target value (`k == 777` vs `LocalVar`).
        let mut cur_expr = cur_expr_root;
        let mut depth = 0usize;
        while let HirExpr::OpCall { op, .. } = cur_expr {
            if let OpBody::Expr(inner) = &scope_spec.op(*op).body {
                cur_expr = inner;
                depth += 1;
                if depth < 16 {
                    continue;
                }
            }
            break;
        }
        if op_name == "OkPass" {
            assert!(
                matches!(cur_expr, HirExpr::BinOp { .. }),
                "{op_name} should resolve to BinOp Add, got {cur_expr:?}"
            );
        } else {
            assert!(
                matches!(cur_expr, HirExpr::Int(v) if *v == expected),
                "{op_name} should resolve to {expected}, got {cur_expr:?}"
            );
        }
    }

    // 8b. Outer INSTANCE param does not leak into target module body or satisfy
    // an inner un-substituted INSTANCE's implicit parameter.
    let bad_leak_mid = "\
---- MODULE BadLeakMid ----
CONSTANT a
Bad == k + a
====
";
    let bad_leak_main = "\
---- MODULE BadLeakMain ----
EXTENDS Integers
Outer(k) == INSTANCE BadLeakMid WITH a <- 0
Check == Outer(10)!Bad
====
";
    assert!(
        compile_from_map(
            &[("BadLeakMid", bad_leak_mid), ("BadLeakMain", bad_leak_main)],
            "BadLeakMain",
            &[]
        )
        .is_err(),
        "outer INSTANCE parameter must not leak into target module body"
    );

    let implicit_leaf_src = "\
---- MODULE ImplicitLeaf ----
CONSTANT k
Val == k
====
";
    let implicit_mid_src = "\
---- MODULE ImplicitMid ----
CONSTANT a
k == 777
L == INSTANCE ImplicitLeaf
Use == L!Val + a
====
";
    let implicit_main_src = "\
---- MODULE ImplicitMain ----
EXTENDS Integers
Outer(k) == INSTANCE ImplicitMid WITH a <- 0
Check == Outer(10)!L!Val = 777
====
";
    let implicit_spec = compile_from_map(
        &[
            ("ImplicitLeaf", implicit_leaf_src),
            ("ImplicitMid", implicit_mid_src),
            ("ImplicitMain", implicit_main_src),
        ],
        "ImplicitMain",
        &[],
    )
    .expect("compile ImplicitMain");
    let OpBody::Expr(HirExpr::BinOp { lhs: imp_lhs, .. }) =
        &implicit_spec.find_op("Check").expect("Check").body
    else {
        panic!("expected eq in Check");
    };
    let mut imp_cur = imp_lhs.as_ref();
    let mut imp_depth = 0usize;
    while let HirExpr::OpCall { op, .. } = imp_cur {
        if let OpBody::Expr(inner) = &implicit_spec.op(*op).body {
            imp_cur = inner;
            imp_depth += 1;
            if imp_depth < 16 {
                continue;
            }
        }
        break;
    }
    assert!(
        matches!(imp_cur, HirExpr::Int(777)),
        "implicit inner INSTANCE must bind Mid local `k == 777`, got {imp_cur:?}"
    );

    // 9. SANY duplicate-definition, duplicate-parameter, and WITH-clause error checks.
    for (tag, src, expected_substr) in [
        (
            "BadDupTop",
            "---- MODULE BadDupTop ----\nA == 1\nA == 2\n====",
            "Duplicate definition of 'A'",
        ),
        (
            "BadDupLet",
            "---- MODULE BadDupLet ----\nOp == LET a == 1\n a == 2 IN a\n====",
            "Multiply-defined symbol 'a' in LET",
        ),
        (
            "BadDupLetRec",
            "---- MODULE BadDupLetRec ----\nOp == LET RECURSIVE A, A\n A == 1 IN A\n====",
            "Multiply-defined symbol 'A' in LET",
        ),
        (
            "BadDupParam",
            "---- MODULE BadDupParam ----\nF(a, a) == a\n====",
            "Multiply-defined parameter 'a'",
        ),
        (
            "BadDupLetParam",
            "---- MODULE BadDupLetParam ----\nOp == LET G(a, a) == a IN G(1, 2)\n====",
            "Multiply-defined parameter 'a'",
        ),
        (
            "BadDupLambda",
            "---- MODULE BadDupLambda ----\nH(P(_,_)) == P(1, 2)\nOp == H(LAMBDA a, a : a)\n====",
            "Multiply-defined parameter 'a'",
        ),
        (
            "BadConstArity",
            "---- MODULE BadConstArity ----\nCONSTANT C(_)\nCONSTANT C(_, _)\n====",
            "redeclared with arity",
        ),
        (
            "BadConstVar",
            "---- MODULE BadConstVar ----\nCONSTANT x\nVARIABLE x\n====",
            "Multiply-defined symbol 'x'",
        ),
        (
            "BadVarConst",
            "---- MODULE BadVarConst ----\nVARIABLE y\nCONSTANT y\n====",
            "Multiply-defined symbol 'y'",
        ),
        (
            "BadLetShadowConst",
            "---- MODULE BadLetShadowConst ----\nCONSTANT C\nInv == LET C == 1 IN C = 1\n====",
            "Multiply-defined symbol 'C' in LET",
        ),
        (
            "BadLetRecShadowConst",
            "---- MODULE BadLetRecShadowConst ----\nCONSTANT C\nInv == LET RECURSIVE C\n C == 1 IN C = 1\n====",
            "Multiply-defined symbol 'C' in LET",
        ),
    ] {
        let err = compile_from_map(&[(tag, src)], tag, &[])
            .expect_err(&format!("expected sema error for {tag}"));
        assert!(
            err.message.contains(expected_substr),
            "unexpected error for {tag}: {}",
            err.message
        );
    }

    let dup_inst_param_src = "---- MODULE BadDupInstParam ----\nCONSTANT c\nM(a, a) == INSTANCE InstScopeLeaf WITH m <- a\n====";
    let inst_param_err = compile_from_map(
        &[
            ("InstScopeLeaf", leaf_src),
            ("BadDupInstParam", dup_inst_param_src),
        ],
        "BadDupInstParam",
        &[],
    )
    .expect_err("duplicate INSTANCE parameter must be rejected");
    assert!(
        inst_param_err
            .message
            .contains("Multiply-defined parameter 'a'"),
        "unexpected error: {}",
        inst_param_err.message
    );

    let dup_with_src =
        "---- MODULE BadDupWith ----\nM == INSTANCE InstScopeLeaf WITH m <- 1, m <- 2\n====";
    assert!(
        compile_from_map(
            &[("InstScopeLeaf", leaf_src), ("BadDupWith", dup_with_src)],
            "BadDupWith",
            &[]
        )
        .is_err(),
        "duplicate WITH LHS must be rejected"
    );
    let bogus_with_src =
        "---- MODULE BadBogusWith ----\nM == INSTANCE InstScopeLeaf WITH m <- 1, bogus <- 2\n====";
    assert!(
        compile_from_map(
            &[
                ("InstScopeLeaf", leaf_src),
                ("BadBogusWith", bogus_with_src)
            ],
            "BadBogusWith",
            &[]
        )
        .is_err(),
        "unknown WITH LHS must be rejected"
    );
    let chain_dup_rec_sub = "---- MODULE ChainDupRecSub ----\nRECURSIVE A, A\nA == 1\n====";
    let chain_dup_rec_main = "---- MODULE ChainDupRecMain ----\nM == INSTANCE ChainDupRecSub\n====";
    assert!(
        compile_from_map(
            &[
                ("ChainDupRecSub", chain_dup_rec_sub),
                ("ChainDupRecMain", chain_dup_rec_main)
            ],
            "ChainDupRecMain",
            &[]
        )
        .is_err(),
        "duplicate RECURSIVE in instantiated module must be rejected"
    );
}

#[test]
fn sany_local_instance_does_not_leak_through_extends_or_instance() {
    let sub_src = "---- MODULE SemSub ----\nSecret == 42\n====";
    let unaliased_sub_src = "---- MODULE SemSub2 ----\nSecret2 == 99\n====";
    let leaf_src = "\
---- MODULE SemLeaf ----
LOCAL S == INSTANCE SemSub
LOCAL INSTANCE SemSub2
Public == 1
====
";
    let mid_src = "\
---- MODULE SemMid ----
EXTENDS SemLeaf
====
";
    let main_aliased_src = "\
---- MODULE SemMainAliased ----
M == INSTANCE SemMid
Bad == M!S!Secret
====
";
    let main_unaliased_src = "\
---- MODULE SemMainUnaliased ----
M == INSTANCE SemMid
Bad == M!Secret2
====
";
    let main_ok_src = "\
---- MODULE SemMainValid ----
M == INSTANCE SemMid
Ok == M!Public
====
";
    let check_main = |main_name, main_src| {
        compile_from_map(
            &[
                ("SemSub", sub_src),
                ("SemSub2", unaliased_sub_src),
                ("SemLeaf", leaf_src),
                ("SemMid", mid_src),
                (main_name, main_src),
            ],
            main_name,
            &[],
        )
    };
    let ext_aliased_src = "\
---- MODULE SemExtAliased ----
EXTENDS SemMid
Bad == S!Secret
====
";
    let ext_unaliased_src = "\
---- MODULE SemExtUnaliased ----
EXTENDS SemMid
Bad == Secret2
====
";
    let ext_ok_src = "\
---- MODULE SemExtOk ----
EXTENDS SemMid
Ok == Public
====
";
    check_main("SemMainValid", main_ok_src).expect("M!Public from SemMid must compile cleanly");
    check_main("SemExtOk", ext_ok_src).expect("Public from EXTENDS SemMid must compile cleanly");
    for (main_name, main_src) in [
        ("SemMainAliased", main_aliased_src),
        ("SemMainUnaliased", main_unaliased_src),
        ("SemExtAliased", ext_aliased_src),
        ("SemExtUnaliased", ext_unaliased_src),
    ] {
        let err = check_main(main_name, main_src).expect_err(&format!(
            "LOCAL INSTANCE in {main_name} must not leak through SemMid"
        ));
        assert!(
            err.message.contains("Unknown")
                || err.message.contains("Undefined")
                || err.message.contains("not defined")
                || err.message.contains("not found"),
            "unexpected error for {main_name}: {}",
            err.message
        );
    }
}

#[test]
fn sany_diamond_extends_and_unused_with_arity_positive() {
    let common = "---- MODULE DiamondCommon ----\nShared == 7\n====";
    let mid_a = "---- MODULE DiamondA ----\nEXTENDS DiamondCommon\nAVal == Shared\n====";
    let mid_b = "---- MODULE DiamondB ----\nEXTENDS DiamondCommon\nBVal == Shared\n====";
    let diamond_top =
        "---- MODULE DiamondTop ----\nEXTENDS DiamondA, DiamondB\nInv == AVal = BVal\n====";
    compile_from_map(
        &[
            ("DiamondCommon", common),
            ("DiamondA", mid_a),
            ("DiamondB", mid_b),
            ("DiamondTop", diamond_top),
        ],
        "DiamondTop",
        &[],
    )
    .expect("diamond EXTENDS of same definition must succeed");

    let leaf_ho = "---- MODULE HoArityLeaf ----\nCONSTANT F(_)\nVal == 1\n====";
    let helper = "---- MODULE HelperOp ----\nBad(a, b) == a + b\nGood(a) == a + 1\n====";
    compile_from_map(
        &[
            ("HoArityLeaf", leaf_ho),
            ("HelperOp", helper),
            (
                "OkUnusedWith",
                "---- MODULE OkUnusedWith ----\nEXTENDS HelperOp\nM == INSTANCE HoArityLeaf WITH F <- Good\nOk == M!Val\n====",
            ),
        ],
        "OkUnusedWith",
        &[],
    )
    .expect("matching-arity unused WITH substitution must succeed");

    compile_from_map(
        &[(
            "OkNegIntegers",
            "---- MODULE OkNegIntegers ----\nEXTENDS Integers\nX == -1\n====",
        )],
        "OkNegIntegers",
        &[],
    )
    .expect("unary minus with EXTENDS Integers must succeed");
}

#[test]
fn sany_shadowing_collisions_arity_and_unary_neg_rejections() {
    let mod_a = "---- MODULE ExtA ----\nFoo == 1\n====";
    let leaf_ho = "---- MODULE HoArityLeaf ----\nCONSTANT F(_)\nVal == 1\n====";
    let helper = "---- MODULE HelperOp ----\nBad(a, b) == a + b\nGood(a) == a + 1\n====";

    for (tag, extra, src, substr) in [
        (
            "LetShadowParam",
            vec![],
            "---- MODULE LetShadowParam ----\nF(a) == LET a == 2 IN a = 2\n====",
            "Multiply-defined symbol 'a' in LET",
        ),
        (
            "LetShadowOuterLet",
            vec![],
            "---- MODULE LetShadowOuterLet ----\nOp == LET y == 1 IN LET y == 2 IN y = 2\n====",
            "Multiply-defined symbol 'y' in LET",
        ),
        (
            "LetShadowQuant",
            vec![],
            "---- MODULE LetShadowQuant ----\nOp == \\E k \\in {1} : LET k == 2 IN k = 2\n====",
            "Multiply-defined symbol 'k' in LET",
        ),
        (
            "OpThenInstAlias",
            vec![("ExtA", mod_a)],
            "---- MODULE OpThenInstAlias ----\nM == 1\nM == INSTANCE ExtA\n====",
            "Multiply-defined symbol 'M'",
        ),
        (
            "InstAliasThenOp",
            vec![("ExtA", mod_a)],
            "---- MODULE InstAliasThenOp ----\nM == INSTANCE ExtA\nM == 1\n====",
            "M",
        ),
        (
            "UnnamedInstThenOp",
            vec![("ExtA", mod_a)],
            "---- MODULE UnnamedInstThenOp ----\nINSTANCE ExtA\nFoo == 2\n====",
            "Duplicate definition of 'Foo'",
        ),
        (
            "ExtThenLocalOp",
            vec![("ExtA", mod_a)],
            "---- MODULE ExtThenLocalOp ----\nEXTENDS ExtA\nFoo == 2\n====",
            "Duplicate definition of 'Foo'",
        ),
        (
            "UnusedWithArityMismatch",
            vec![("HoArityLeaf", leaf_ho), ("HelperOp", helper)],
            "---- MODULE UnusedWithArityMismatch ----\nEXTENDS HelperOp\nM == INSTANCE HoArityLeaf WITH F <- Bad\nOk == M!Val\n====",
            "Arity mismatch",
        ),
        (
            "NegWithoutIntegers",
            vec![],
            "---- MODULE NegWithoutIntegers ----\nEXTENDS Naturals\nBad == -1\n====",
            "EXTENDS Integers",
        ),
    ] {
        let mut mods = extra;
        mods.push((tag, src));
        let err =
            compile_from_map(&mods, tag, &[]).expect_err(&format!("expected sema error for {tag}"));
        assert!(
            err.message.contains(substr),
            "expected error containing {substr:?} for {tag}, got {:?}",
            err.message
        );
    }
}

#[test]
fn sany_selectseq_sortseq_callback_arity_validation() {
    let ok_src = "\
---- MODULE SeqCbOk ----
EXTENDS Naturals, Sequences, TLC
One(a) == TRUE
Two(a, b) == a < b
Ho(F(_), G(_, _)) == SelectSeq(<<>>, F) = <<>> /\\ SortSeq(<<>>, G) = <<>>
Ok ==
    /\\ SelectSeq(<<>>, LAMBDA a : TRUE) = <<>>
    /\\ SelectSeq(<<>>, One) = <<>>
    /\\ (LET L(a) == TRUE IN SelectSeq(<<>>, L)) = <<>>
    /\\ SortSeq(<<>>, LAMBDA a, b : a < b) = <<>>
    /\\ SortSeq(<<>>, Two) = <<>>
    /\\ (LET C(a, b) == a <= b IN SortSeq(<<>>, C)) = <<>>
    /\\ Ho(One, Two)
====
";
    compile_from_map(&[("SeqCbOk", ok_src)], "SeqCbOk", &[])
        .expect("valid SelectSeq/SortSeq callbacks must compile cleanly");

    for (tag, src) in [
        (
            "SelectLambda2",
            "---- MODULE SelectLambda2 ----\nEXTENDS Sequences\nBad == SelectSeq(<<>>, LAMBDA a, b : TRUE)\n====",
        ),
        (
            "SortLambda1",
            "---- MODULE SortLambda1 ----\nEXTENDS Sequences, TLC\nBad == SortSeq(<<>>, LAMBDA a : TRUE)\n====",
        ),
        (
            "SelectOp2",
            "---- MODULE SelectOp2 ----\nEXTENDS Sequences\nTwo(a, b) == TRUE\nBad == SelectSeq(<<>>, Two)\n====",
        ),
        (
            "SortOp1",
            "---- MODULE SortOp1 ----\nEXTENDS Sequences, TLC\nOne(a) == TRUE\nBad == SortSeq(<<>>, One)\n====",
        ),
        (
            "SelectLocal2",
            "---- MODULE SelectLocal2 ----\nEXTENDS Sequences\nBad == LET F(a, b) == TRUE IN SelectSeq(<<>>, F)\n====",
        ),
        (
            "SortLocal1",
            "---- MODULE SortLocal1 ----\nEXTENDS Sequences, TLC\nBad == LET F(a) == TRUE IN SortSeq(<<>>, F)\n====",
        ),
        (
            "SelectScalar",
            "---- MODULE SelectScalar ----\nEXTENDS Sequences\nBad == SelectSeq(<<>>, 42)\n====",
        ),
        (
            "SortScalar",
            "---- MODULE SortScalar ----\nEXTENDS Sequences, TLC\nBad == SortSeq(<<>>, 42)\n====",
        ),
        (
            "SelectLetOpArg",
            "---- MODULE SelectLetOpArg ----\nEXTENDS Sequences\nBad == SelectSeq(<<>>, LET L(a) == TRUE IN L)\n====",
        ),
        (
            "SortLetOpArg",
            "---- MODULE SortLetOpArg ----\nEXTENDS Sequences, TLC\nBad == SortSeq(<<>>, LET C(a, b) == a <= b IN C)\n====",
        ),
    ] {
        let err = compile_from_map(&[(tag, src)], tag, &[])
            .expect_err(&format!("expected callback arity error for {tag}"));
        assert!(
            err.message.contains("requires arity"),
            "unexpected error for {tag}: {}",
            err.message
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn sany_round9_with_neg_extends_first_wins_and_m7_isolation() {
    // 1. Unary '-' inside INSTANCE ... WITH preserves outer EXTENDS Integers.
    let mid_c = "---- MODULE MidC ----\nCONSTANT c\nGet == c\n====";
    let inst_neg_with = "\
---- MODULE InstWithNeg ----
EXTENDS Integers
M == INSTANCE MidC WITH c <- -1
P(v) == INSTANCE MidC WITH c <- -v
Inv == M!Get = -1 /\\ P(1)!Get = -1
====
";
    compile_from_map(
        &[("MidC", mid_c), ("InstWithNeg", inst_neg_with)],
        "InstWithNeg",
        &[],
    )
    .expect("unary '-' in INSTANCE WITH must succeed when outer EXTENDS Integers");

    // 2. EXTENDS and unnamed INSTANCE follow TLC/SANY first-definition-wins parity.
    let mod_a = "---- MODULE ExtA ----\nFoo == 1\n====";
    let mod_b = "---- MODULE ExtB ----\nFoo == 2\nBar == Foo + 10\n====";
    let conf_ext = "\
---- MODULE ConfExt ----
EXTENDS ExtA, ExtB
Inv == Foo = 1 /\\ Bar = 12
====
";
    let conf_spec = compile_from_map(
        &[("ExtA", mod_a), ("ExtB", mod_b), ("ConfExt", conf_ext)],
        "ConfExt",
        &[],
    )
    .expect("Conflicting EXTENDS must use first definition (ExtA)");
    let OpBody::Expr(HirExpr::And(parts, _)) = &conf_spec.find_op("Inv").unwrap().body else {
        panic!("expected And in ConfExt!Inv");
    };
    let HirExpr::BinOp { lhs: foo_lhs, .. } = &parts[0] else {
        panic!("expected Eq");
    };
    let HirExpr::OpCall {
        op: resolved_foo, ..
    } = foo_lhs.as_ref()
    else {
        panic!("expected OpCall for Foo");
    };
    assert!(matches!(
        &conf_spec.op(*resolved_foo).body,
        OpBody::Expr(HirExpr::Int(1))
    ));

    let top_mod = "---- MODULE ExtTop ----\nEXTENDS ExtA, ExtB\n====";
    let inst_ext_dup = "\
---- MODULE InstExtDup ----
M == INSTANCE ExtTop
Inv == M!Foo = 1 /\\ M!Bar = 12
====
";
    let inst_spec = compile_from_map(
        &[
            ("ExtA", mod_a),
            ("ExtB", mod_b),
            ("ExtTop", top_mod),
            ("InstExtDup", inst_ext_dup),
        ],
        "InstExtDup",
        &[],
    )
    .expect("InstExtDup must resolve M!Foo from ExtA and M!Bar using ExtB!Foo");
    let OpBody::Expr(HirExpr::And(iparts, _)) = &inst_spec.find_op("Inv").unwrap().body else {
        panic!("expected And in InstExtDup!Inv");
    };
    let HirExpr::BinOp { lhs: mfoo_lhs, .. } = &iparts[0] else {
        panic!("expected Eq");
    };
    let HirExpr::OpCall { op: mfoo_op, .. } = mfoo_lhs.as_ref() else {
        panic!("expected OpCall for M!Foo");
    };
    assert!(matches!(
        &inst_spec.op(*mfoo_op).body,
        OpBody::Expr(HirExpr::Int(1))
    ));
    let HirExpr::BinOp { lhs: mbar_lhs, .. } = &iparts[1] else {
        panic!("expected Eq");
    };
    let HirExpr::OpCall { op: mbar_op, .. } = mbar_lhs.as_ref() else {
        panic!("expected OpCall for M!Bar");
    };
    assert!(matches!(
        &inst_spec.op(*mbar_op).body,
        OpBody::Expr(HirExpr::BinOp { lhs, .. })
            if matches!(lhs.as_ref(), HirExpr::OpCall { op, .. }
                if matches!(&inst_spec.op(*op).body, OpBody::Expr(HirExpr::Int(2))))
    ));

    compile_from_map(
        &[
            ("ExtA", mod_a),
            (
                "UnnamedInstDup",
                "---- MODULE UnnamedInstDup ----\nFoo == 2\nINSTANCE ExtA\nInv == Foo = 2\n====",
            ),
        ],
        "UnnamedInstDup",
        &[],
    )
    .expect("Foo == 2 followed by unnamed INSTANCE ExtA must succeed with first-wins");

    // 3. M7 killer: outer INSTANCE parameter `p` must NOT satisfy inner INSTANCE `CONSTANT p` implicitly.
    let m7_leaf_unused = "---- MODULE M7LeafUnused ----\nCONSTANT p\nVal == 1\n====";
    let m7_leaf_used = "---- MODULE M7LeafUsed ----\nCONSTANT p\nGet == p\n====";
    let m7_mid_no_p_unused = "\
---- MODULE M7MidNoPUnused ----
CONSTANT c
L == INSTANCE M7LeafUnused
Out == L!Val + c
====
";
    let err_unused = compile_from_map(
        &[
            ("M7LeafUnused", m7_leaf_unused),
            ("M7MidNoPUnused", m7_mid_no_p_unused),
            (
                "M7MainUnused",
                "---- MODULE M7MainUnused ----\nM(p) == INSTANCE M7MidNoPUnused WITH c <- p\nOk == M(1)!Out\n====",
            ),
        ],
        "M7MainUnused",
        &[],
    )
    .expect_err("outer M(p) must NOT implicitly bind inner Leaf CONSTANT p");
    assert!(
        err_unused
            .message
            .contains("Missing substitution for parameter 'p'"),
        "unexpected M7 unused error: {}",
        err_unused.message
    );

    let m7_mid_no_p_used = "\
---- MODULE M7MidNoPUsed ----
CONSTANT c
L == INSTANCE M7LeafUsed
Out == L!Get + c
====
";
    let err_used = compile_from_map(
        &[
            ("M7LeafUsed", m7_leaf_used),
            ("M7MidNoPUsed", m7_mid_no_p_used),
            (
                "M7MainUsed",
                "---- MODULE M7MainUsed ----\nM(p) == INSTANCE M7MidNoPUsed WITH c <- p\nOk == M(1)!Out\n====",
            ),
        ],
        "M7MainUsed",
        &[],
    )
    .expect_err("outer M(p) must NOT satisfy inner Leaf Get == p");
    assert!(
        err_used
            .message
            .contains("Missing substitution for parameter 'p'"),
        "unexpected M7 used error: {}",
        err_used.message
    );

    let m7_mid_with_p = "\
---- MODULE M7MidWithP ----
EXTENDS Integers
CONSTANT c
p == 99
L == INSTANCE M7LeafUsed
Out == L!Get + c
====
";
    let m7_ok = compile_from_map(
        &[
            ("M7LeafUsed", m7_leaf_used),
            ("M7MidWithP", m7_mid_with_p),
            (
                "M7MainOk",
                "---- MODULE M7MainOk ----\nEXTENDS Integers\nM(p) == INSTANCE M7MidWithP WITH c <- p\nOk == M(10)!Out\n====",
            ),
        ],
        "M7MainOk",
        &[],
    )
    .expect("Mid defining p == 99 must bind inner Leaf!Get to Mid!p");
    let get_op = m7_ok
        .ops
        .iter()
        .find(|o| o.name.ends_with("!Get"))
        .expect("!Get op");
    assert!(
        matches!(
            &get_op.body,
            OpBody::Expr(HirExpr::OpCall { op, .. })
                if matches!(&m7_ok.op(*op).body, OpBody::Expr(HirExpr::Int(99)))
        ),
        "M7LeafUsed!Get must call Mid!p (99), got {:?}",
        get_op.body
    );
}

#[test]
fn sany_prime_and_unchanged_level_validation() {
    let valid_src = "\
---- MODULE LevelValid ----
EXTENDS Integers
VARIABLE x
R3Hold(z) == UNCHANGED z
R8Apply(F(_), a) == F(a)
R8ApplyHO(Op(_)) == ENABLED (Op(0) /\\ x' = 2)
Init == x = 0
Next ==
    /\\ x' = 1
    /\\ (ENABLED (x' = 1))'
    /\\ UNCHANGED (ENABLED (x' = 1))
    /\\ R8Apply(LAMBDA a : ENABLED (x' = 2 /\\ a), x = 1)'
    /\\ LET q == (x = 0)
           F(u) == q
       IN q /\\ R8ApplyHO(F)'
    /\\ (\\E k \\in {x} : UNCHANGED k)
PropHold == [][R3Hold(x)]_x
====
";
    compile_from_map(&[("LevelValid", valid_src)], "LevelValid", &[])
        .expect("valid level expressions must pass SANY level check");

    for (tag, src) in [
        (
            "UnchLetPrimeDead",
            "---- MODULE UnchLetPrimeDead ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1 /\\ LET p == IF FALSE THEN x' ELSE 1 IN UNCHANGED p\n====",
        ),
        (
            "UnchIfFalsePrime",
            "---- MODULE UnchIfFalsePrime ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1 /\\ UNCHANGED (IF FALSE THEN x' ELSE 1)\n====",
        ),
        (
            "UnchOpPrimeDead",
            "---- MODULE UnchOpPrimeDead ----\nVARIABLE x\nP == IF FALSE THEN x' ELSE 1\nInit == x = 0\nNext == x' = 1 /\\ UNCHANGED P\n====",
        ),
        (
            "PrimeOfPrime",
            "---- MODULE PrimeOfPrime ----\nVARIABLE x\nInit == x = 0\nNext == (x')' = 1\n====",
        ),
        (
            "HoldOfPrime",
            "---- MODULE HoldOfPrime ----\nVARIABLE x\nR3Hold(z) == UNCHANGED z\nInit == x = 0\nNext == x' = 1 /\\ R3Hold(x')\n====",
        ),
        (
            "EnabledOfNestedUnchangedPrime",
            "---- MODULE EnabledOfNestedUnchangedPrime ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1 /\\ ENABLED (UNCHANGED (x'))\n====",
        ),
        (
            "EnabledOfDoublePrime",
            "---- MODULE EnabledOfDoublePrime ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1 /\\ ENABLED ((x')' = 1)\n====",
        ),
    ] {
        let err = compile_from_map(&[(tag, src)], tag, &[])
            .expect_err(&format!("expected SANY level error for {tag}"));
        assert!(
            err.message.contains("exceeds the maximum level allowed"),
            "unexpected level error for {tag}: {}",
            err.message
        );
    }
}

#[test]
fn sany_round10_level_checks_reject_temporal_ho_except_and_assume() {
    for (tag, src) in [
        (
            "WfOfTemporal",
            "---- MODULE WfOfTemporal ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ WF_x([](x = 0))\n====",
        ),
        (
            "BoxActOfTemporal",
            "---- MODULE BoxActOfTemporal ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][ [](x >= 0) ]_x\n====",
        ),
        (
            "ShortCircuitEnabledTemporal",
            "---- MODULE ShortCircuitEnabledTemporal ----\nVARIABLE x\nInit == x = 0 /\\ (FALSE /\\ ENABLED ([](x = 0)))\nNext == x' = x\n====",
        ),
        (
            "HigherOrderPrimeMismatch",
            "---- MODULE HigherOrderPrimeMismatch ----\nVARIABLE x\nP(z) == z' = 1\nH(F(_), a) == F(a')\nInit == x = 0\nNext == x' = x /\\ (FALSE /\\ H(P, x))\n====",
        ),
        (
            "HigherOrderArgPrimeMismatch",
            "---- MODULE HigherOrderArgPrimeMismatch ----\nVARIABLE x\nP(z) == z' = 1\nApply(F(_), a) == F(a)\nInit == x = 0\nNext == Apply(P, x')\n====",
        ),
        (
            "HigherOrderWrapperPrimeMismatch",
            "---- MODULE HigherOrderWrapperPrimeMismatch ----\nVARIABLE x\nP(z) == z' = 1\nH(F(_), a) == F(a')\nWrap(Q(_), b) == H(Q, b)\nInit == x = 0\nNext == Wrap(P, x)\n====",
        ),
        (
            "ExceptAtPrimedAction",
            "---- MODULE ExceptAtPrimedAction ----\nVARIABLE x\nInit == x = [i \\in {1} |-> 0]\nNext == x' = [x' EXCEPT ![1] = (@)']\n====",
        ),
    ] {
        let err = compile_from_map(&[(tag, src)], tag, &[])
            .expect_err(&format!("expected SANY level error for {tag}"));
        assert!(
            err.message.contains("exceeds the maximum level allowed"),
            "unexpected level error for {tag}: {}",
            err.message
        );
    }

    let assume_state_err = compile_from_map(
        &[(
            "AssumeStateBad",
            "---- MODULE AssumeStateBad ----\nVARIABLE x\nASSUME TRUE \\/ x = 0\nInit == x = 0\nNext == x' = x\n====",
        )],
        "AssumeStateBad",
        &[],
    )
    .expect_err("ASSUME with state variable must fail level check");
    assert!(
        assume_state_err
            .message
            .contains("assumptions must be level 0"),
        "unexpected ASSUME level error: {}",
        assume_state_err.message
    );
}

#[test]
fn sany_round10_with_ops_forward_recursive_builtin_ho_and_outer_param_shadowing() {
    let sub_tla = "\
---- MODULE InstOpSub ----
CONSTANT F(_, _), _ + _
SumF(a, b) == F(a, b)
SumPlus(a, b) == a + b
====";
    let mid_tla = "\
---- MODULE MidShadow ----
EXTENDS Naturals
CONSTANT k
Leaf == INSTANCE InstOpSub WITH F <- LAMBDA a, b : a + b, + <- LAMBDA a, b : a * b
LocalSum(a, b) == a + b
====";
    let main_tla = "\
---- MODULE MainOps ----
EXTENDS Integers, Sequences
RECURSIVE KeepPos(_)
VARIABLE x
App1(G(_), v) == G(v)
MyAdd(a, b) == a + b
M == INSTANCE InstOpSub WITH F <- +, + <- MyAdd
Init == x = Len(SelectSeq(<<1, 2>>, KeepPos)) + App1(-., 1) + App1(Head, <<3>>)
Next == x' = M!SumF(1, 2) + M!SumPlus(2, 3)
KeepPos(n) == n > 0
====";
    compile_from_map(
        &[
            ("InstOpSub", sub_tla),
            ("MidShadow", mid_tla),
            ("MainOps", main_tla),
        ],
        "MainOps",
        &[],
    )
    .expect("operator WITH, -. / Head higher-order args, and forward RECURSIVE should compile");

    let leaf2 = "\
---- MODULE Leaf2 ----
CONSTANT F(_, _)
CallF(a, b) == F(a, b)
====";
    let mid2 = "\
---- MODULE Mid2 ----
EXTENDS Naturals
k(a, b) == a + b
L == INSTANCE Leaf2 WITH F <- k
====";
    let top2 = "\
---- MODULE Top2 ----
VARIABLE x
Outer(k) == INSTANCE Mid2
Init == x = Outer(99)!L!CallF(2, 3)
Next == x' = x
====";
    compile_from_map(
        &[("Leaf2", leaf2), ("Mid2", mid2), ("Top2", top2)],
        "Top2",
        &[],
    )
    .expect(
        "Mid's own k(a, b) must not be shadowed by Outer(k) in L == INSTANCE Leaf2 WITH F <- k",
    );

    let paren_bad = "\
---- MODULE ParenWithBad ----
Op(a, b) == a
M == INSTANCE Leaf2 WITH F <- (Op)
====";
    assert!(
        compile_from_map(
            &[("Leaf2", leaf2), ("ParenWithBad", paren_bad)],
            "ParenWithBad",
            &[]
        )
        .is_err(),
        "F <- (Op) must be rejected like TLC"
    );

    compile_from_map(
        &[(
            "ConstHoParamOk",
            "---- MODULE ConstHoParamOk ----\nVARIABLE x\nK(z) == TRUE\nApply(F(_), a) == F(a)\nInit == x = 0\nNext == Apply(K, x')\n====",
        )],
        "ConstHoParamOk",
        &[],
    )
    .expect("higher-order operator ignoring its parameter should allow action-level argument");
}

#[test]
fn round11_ho_let_levels_temporal_bare_action_and_user_infix() {
    let bad_ho_lets = [
        (
            "HoLetIfFalse",
            "---- MODULE HoLetIfFalse ----\nVARIABLE x\nInit == x = 0\nNext == LET Apply(G(_)) == IF FALSE THEN G(x') ELSE x' = x  Id(a) == a' = 1 IN Apply(Id)\n====",
        ),
        (
            "HoLetDirect",
            "---- MODULE HoLetDirect ----\nVARIABLE x\nInit == x = 0\nNext == LET Apply(G(_)) == G(x')  Id(a) == a' = 1 IN Apply(Id)\n====",
        ),
        (
            "HoLetOpTakesLocal",
            "---- MODULE HoLetOpTakesLocal ----\nVARIABLE x\nOp(F(_)) == IF FALSE THEN F(x') ELSE x' = x\nInit == x = 0\nNext == LET H(a) == a' = 1 IN Op(H)\n====",
        ),
        (
            "HoLetNested",
            "---- MODULE HoLetNested ----\nVARIABLE x\nInit == x = 0\nNext == LET A(F(_)) == IF FALSE THEN F(x') ELSE x' = x IN LET B(a) == a' = 1 IN A(B)\n====",
        ),
        (
            "HoLetPassParam",
            "---- MODULE HoLetPassParam ----\nVARIABLE x\nOuter(G(_)) == LET Apply(F(_)) == IF FALSE THEN F(x') ELSE x' = x IN Apply(G)\nH(a) == a' = 1\nInit == x = 0\nNext == Outer(H)\n====",
        ),
        (
            "HoLetIndirect",
            "---- MODULE HoLetIndirect ----\nVARIABLE x\nId(a) == a' = 1\nWrap(G(_), v) == IF FALSE THEN G(v) ELSE TRUE\nInit == x = 0\nNext == LET Apply(F(_)) == Wrap(F, x') IN Apply(Id) /\\ x' = x\n====",
        ),
        (
            "HoLetOuterCaptVar",
            "---- MODULE HoLetOuterCaptVar ----\nVARIABLE x\nOuter2(H(_), v) == LET Apply(F(_)) == IF FALSE THEN F(v) ELSE TRUE IN Apply(H)\nId(a) == a' = 1\nInit == x = 0\nNext == Outer2(Id, x')\n====",
        ),
    ];
    for (name, src) in bad_ho_lets {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must be rejected at compile time"
        );
    }

    compile_from_map(
        &[(
            "HoLetOk",
            "---- MODULE HoLetOk ----\nEXTENDS Naturals\nVARIABLE x\nOuter(G(_)) == LET Apply(F(_)) == F(x) IN Apply(G)\nH(a) == a' = 1\nInit == x = 0\nNext == LET Apply(F(_)) == F(x)  Id(a) == a' = a + 1 IN Apply(Id) /\\ Outer(H)\n====",
        )],
        "HoLetOk",
        &[],
    )
    .expect("HO LET passing state-level x to prime-using callable must compile");
}

#[test]
fn round11_temporal_bare_action_and_user_infix() {
    let bad_temporal = [
        (
            "BoxAct",
            "---- MODULE BoxAct ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == [](x' = x)\n====",
        ),
        (
            "BoxIfFalseAct",
            "---- MODULE BoxIfFalseAct ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == [](IF FALSE THEN x' = 1 ELSE TRUE)\n====",
        ),
        (
            "DiamondAct",
            "---- MODULE DiamondAct ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == <>(x' = x)\n====",
        ),
        (
            "LeadsToAct1",
            "---- MODULE LeadsToAct1 ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == (x' = x) ~> TRUE\n====",
        ),
        (
            "LeadsToAct2",
            "---- MODULE LeadsToAct2 ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == TRUE ~> (x' = x)\n====",
        ),
        (
            "BoxOrShortCircuit",
            "---- MODULE BoxOrShortCircuit ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == TRUE \\/ [](x' = x)\n====",
        ),
    ];
    for (name, src) in bad_temporal {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} bare action inside temporal op must be rejected"
        );
    }

    compile_from_map(
        &[(
            "TemporalOk",
            "---- MODULE TemporalOk ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == []<>(x = 0) /\\ <>[](x = 0) /\\ (([](x = 0)) ~> (<>(x = 0)))\nSpec == Init /\\ [][Next]_x\n====",
        )],
        "TemporalOk",
        &[],
    )
    .expect("state/temporal inside [], <>, ~> and [][A]_v must compile");

    let sub_oplus = "\
---- MODULE SubOplus ----
CONSTANT _ \\oplus _
ApplyOplus(a, b) == a \\oplus b
====";
    let main_oplus = "\
---- MODULE MainOplus ----
EXTENDS Naturals
VARIABLE x
MyOp(a, b) == 10 * a + b
S == INSTANCE SubOplus WITH \\oplus <- MyOp
Init == x = S!ApplyOplus(2, 3)
Next == x' = x
====";
    compile_from_map(
        &[("SubOplus", sub_oplus), ("MainOplus", main_oplus)],
        "MainOplus",
        &[],
    )
    .expect("user infix CONSTANT _ \\oplus _ + WITH \\oplus <- MyOp must compile");

    assert!(
        compile_from_map(
            &[(
                "UndefUserInfix",
                "---- MODULE UndefUserInfix ----\nVARIABLE x\nInit == x = (1 \\oplus 2)\nNext == x' = x\n===="
            )],
            "UndefUserInfix",
            &[]
        )
        .is_err(),
        "unbound user infix operator must error cleanly"
    );
}

#[test]
fn round12_with_qualified_arity_kills_m6() {
    let sub = "\
---- MODULE R12Sub ----
CONSTANT c, F(_)
Ok == 1
====";
    let m2 = "\
---- MODULE R12M2 ----
EXTENDS Naturals
Zero == 1
One(a) == a + 1
Two(a, b) == a + b
====";
    let m2p = "\
---- MODULE R12M2P ----
EXTENDS Naturals
CONSTANT k
Add(a) == a + k
====";

    // Kills M6 in lower.rs:1064 (LAMBDA arity mismatch on unused CONSTANT F(_)).
    let bad_lambda_unused = "\
---- MODULE BadLambdaUnused ----
Sub == INSTANCE R12Sub WITH c <- 1, F <- LAMBDA a, b : a + b
Use == Sub!Ok
====";
    let err_lam = compile_from_map(
        &[("R12Sub", sub), ("BadLambdaUnused", bad_lambda_unused)],
        "BadLambdaUnused",
        &[],
    )
    .expect_err("unused WITH F <- LAMBDA(2) for F(_) must fail");
    assert!(err_lam.message.contains("Arity mismatch"), "{}", err_lam);

    let bad_qual = [
        (
            "QualTwoToZero",
            "M2 == INSTANCE R12M2\nSub == INSTANCE R12Sub WITH c <- M2!Two, F <- M2!One\nUse == Sub!Ok\n",
        ),
        (
            "QualZeroToOne",
            "M2 == INSTANCE R12M2\nSub == INSTANCE R12Sub WITH c <- 1, F <- M2!Zero\nUse == Sub!Ok\n",
        ),
        (
            "QualMissing",
            "M2 == INSTANCE R12M2\nSub == INSTANCE R12Sub WITH c <- M2!NoSuch, F <- M2!One\nUse == Sub!Ok\n",
        ),
        (
            "QualParamWrongCount",
            "M2P(k) == INSTANCE R12M2P\nSub == INSTANCE R12Sub WITH c <- 1, F <- M2P!Add\nUse == Sub!Ok\n",
        ),
    ];
    for (name, body) in bad_qual {
        let src = format!("---- MODULE {name} ----\n{body}====");
        assert!(
            compile_from_map(
                &[
                    ("R12Sub", sub),
                    ("R12M2", m2),
                    ("R12M2P", m2p),
                    (name, &src)
                ],
                name,
                &[]
            )
            .is_err(),
            "{name} must be rejected at INSTANCE WITH time"
        );
    }

    let ok_src = "\
---- MODULE R12QualOk ----
M2 == INSTANCE R12M2
M2P(k) == INSTANCE R12M2P
S1 == INSTANCE R12Sub WITH c <- M2!Zero, F <- M2!One
S2 == INSTANCE R12Sub WITH c <- 1, F <- M2P(5)!Add
Use == S1!Ok = 1 /\\ S2!Ok = 1
====";
    compile_from_map(
        &[
            ("R12Sub", sub),
            ("R12M2", m2),
            ("R12M2P", m2p),
            ("R12QualOk", ok_src),
        ],
        "R12QualOk",
        &[],
    )
    .expect("valid qualified WITH substitutions must compile");
}

#[test]
fn round12_ho_let_and_infix_lowering() {
    let bad_cases = [
        (
            "HoLetOpAction",
            "---- MODULE HoLetOpAction ----\nVARIABLE x\nApp(F(_), a) == F(a)\nInit == x = 0\nNext == App(LET P(p) == p' = 1 IN P, x')\n====",
        ),
        (
            "HoLetOpUnused",
            "---- MODULE HoLetOpUnused ----\nVARIABLE x\nApp(F(_), a) == a = 0\nInit == x = 0\nNext == App(LET P(p) == p = 0 IN P, x) /\\ x' = x\n====",
        ),
        (
            "HoLetLambdaAction",
            "---- MODULE HoLetLambdaAction ----\nVARIABLE x\nApp(F(_), a) == F(a)\nInit == x = 0\nNext == App(LET c == 1 IN LAMBDA p : p' = c, x')\n====",
        ),
        (
            "HoScalarToHoParam",
            "---- MODULE HoScalarToHoParam ----\nVARIABLE x\nApp(F(_), a) == F(a)\nInit == x = 0\nNext == App(1, x) /\\ x' = x\n====",
        ),
        (
            "HoWrongArityOp",
            "---- MODULE HoWrongArityOp ----\nVARIABLE x\nApp(F(_), a) == F(a)\nG(a, b) == a = b\nInit == x = 0\nNext == App(G, x) /\\ x' = x\n====",
        ),
        (
            "ReturnLocalHo",
            "---- MODULE ReturnLocalHo ----\nBad == LET P(p) == p = 0 IN P\n====",
        ),
        (
            "PassHoToZeroParam",
            "---- MODULE PassHoToZeroParam ----\nId(a) == a\nP(p) == p = 0\nBad == Id(P)\n====",
        ),
        (
            "LetInfixShadow",
            "---- MODULE LetInfixShadow ----\nEXTENDS Naturals\na ++ b == a + b\nBad == LET a ++ b == a * b IN 2 ++ 3\n====",
        ),
    ];
    for (name, src) in bad_cases {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must be rejected at compile time"
        );
    }

    let ok_src = "\
---- MODULE R12HoAndInfixOk ----
EXTENDS Naturals
VARIABLE x
App1(F(_), a) == F(a)
App2(G(_), a) == App1(G, a)
P(p) == p = 0
a ++ b == a + b
Init == x = (LET a -- b == a * b IN 2 -- 3) - 6
Next == App2(P, x) /\\ (LET App(F(_), a) == F(a) IN App(P, x)) /\\ (1 ++ 2) = 3 /\\ x' = x
====";
    compile_from_map(&[("R12HoAndInfixOk", ok_src)], "R12HoAndInfixOk", &[])
        .expect("valid HO param forwarding, local HO op, and user infix def must compile");
}

#[test]
fn round13_let_ho_deps_unused_with_rhs_and_std_op_redef() {
    // 1. LET HO arg deps (kills M9 in lower.rs:3175 and tests nested/outer LET propagation, M2).
    for (name, src) in [
        (
            "LetHoSelfApply",
            "---- MODULE LetHoSelfApply ----\nVARIABLE x\nPrimeOp(v) == v' = v\nInit == x = 0\nNext == LET Apply(F(_), y) == F(y) IN Apply(PrimeOp, x')\n====",
        ),
        (
            "LetHoOuterForward",
            "---- MODULE LetHoOuterForward ----\nVARIABLE x\nPrimeOp(v) == v' = v\nTest(F(_), a) == LET G(y) == F(y) IN G(a)\nInit == x = 0\nNext == Test(PrimeOp, x')\n====",
        ),
        (
            "LetHoDeadConst",
            "---- MODULE LetHoDeadConst ----\nVARIABLE x\nPrimeOp(v) == v' = v\nTest(F(_)) == LET G == F(x') IN TRUE\nInit == x = 0\nNext == Test(PrimeOp)\n====",
        ),
        (
            "LetHoDeadOuterParam",
            "---- MODULE LetHoDeadOuterParam ----\nVARIABLE x\nPrimeOp(v) == v' = v\nTest(F(_), a) == LET G == F(a) IN TRUE\nInit == x = 0\nNext == Test(PrimeOp, x')\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must be rejected as a level error"
        );
    }

    // Dead param-only G(y) == F(y) IN TRUE matches TLC (allowed).
    compile_from_map(
        &[(
            "LetHoDeadParamOnlyOk",
            "---- MODULE LetHoDeadParamOnlyOk ----\nVARIABLE x\nPrimeOp(v) == v' = v\nTest(F(_), a) == LET G(y) == F(y) IN TRUE\nInit == x = 0\nNext == Test(PrimeOp, x') /\\ x' = x\n====",
        )],
        "LetHoDeadParamOnlyOk",
        &[],
    )
    .expect("dead G(y) == F(y) matches TLC");

    // 2. Unused INSTANCE WITH unknown RHS symbol (R1 MEDIUM-3).
    let sub = "---- MODULE R13Sub ----\nCONSTANT c, V\nVARIABLE x\nOk == x = x\n====";
    for (name, src) in [
        (
            "InstUnusedBadIdent",
            "---- MODULE InstUnusedBadIdent ----\nVARIABLE x\nS == INSTANCE R13Sub WITH c <- NoSuch, V <- 1\nInit == x = 0\nNext == S!Ok /\\ x' = x\n====",
        ),
        (
            "InstUnusedBadExpr",
            "---- MODULE InstUnusedBadExpr ----\nEXTENDS Naturals\nVARIABLE x\nS == INSTANCE R13Sub WITH c <- 1 + NoSuch, V <- 1\nInit == x = 0\nNext == S!Ok /\\ x' = x\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[("R13Sub", sub), (name, src)], name, &[]).is_err(),
            "{name} must reject unknown WITH RHS even when unused"
        );
    }

    // 3. Redefining imported std-module operators rejected; unimported '+' allowed (R1 MEDIUM-4).
    for (name, src) in [
        (
            "RedefPlus",
            "---- MODULE RedefPlus ----\nEXTENDS Naturals\na + b == a\nA == 1 + 2\n====",
        ),
        (
            "RedefSeqConcat",
            "---- MODULE RedefSeqConcat ----\nEXTENDS Sequences\na \\o b == a\nA == <<1>> \\o <<2>>\n====",
        ),
        (
            "RedefTlcMapTo",
            "---- MODULE RedefTlcMapTo ----\nEXTENDS TLC\na :> b == a\nA == 1 :> 2\n====",
        ),
        (
            "RedefLetPlus",
            "---- MODULE RedefLetPlus ----\nEXTENDS Naturals\nA == LET a + b == a IN 1 + 2\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must reject redefining imported std operator"
        );
    }
    compile_from_map(
        &[(
            "UnimportedPlusDefOk",
            "---- MODULE UnimportedPlusDefOk ----\na + b == a\nA == 1 + 2\n====",
        )],
        "UnimportedPlusDefOk",
        &[],
    )
    .expect("defining '+' without EXTENDS Naturals must be allowed");
}

#[test]
fn round14_shadowing_inst_arity_and_std_decls() {
    // R1-H1: duplicate / shadowed binders and params rejected.
    for (name, src) in [
        (
            "DupTupleBinder",
            "---- MODULE DupTupleBinder ----\nVARIABLE x\nInit == x = 0 /\\ (\\E <<a, a>> \\in {<<1, 2>>} : TRUE)\nNext == x' = x\n====",
        ),
        (
            "DupListBinder",
            "---- MODULE DupListBinder ----\nVARIABLE x\nInit == x = 0 /\\ (\\A a \\in {1}, a \\in {2} : a = 2)\nNext == x' = x\n====",
        ),
        (
            "NestedBinderShadow",
            "---- MODULE NestedBinderShadow ----\nVARIABLE x\nInit == x = 0 /\\ (\\A a \\in {1} : \\A a \\in {2} : a = 2)\nNext == x' = x\n====",
        ),
        (
            "ParamBinderShadow",
            "---- MODULE ParamBinderShadow ----\nVARIABLE x\nF(a) == \\E a \\in {2} : a = 2\nInit == x = 0 /\\ F(1)\nNext == x' = x\n====",
        ),
        (
            "VarBinderShadow",
            "---- MODULE VarBinderShadow ----\nVARIABLE x\nInit == x = 0 /\\ (\\E x \\in {0} : x = 0)\nNext == x' = x\n====",
        ),
        (
            "StdOpConstDecl",
            "---- MODULE StdOpConstDecl ----\nEXTENDS Naturals\nCONSTANT _ + _\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "StdOpVarDecl",
            "---- MODULE StdOpVarDecl ----\nEXTENDS Sequences\nVARIABLE Len\nInit == Len = 0\nNext == Len' = 0\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must be rejected"
        );
    }

    // R1-M1: chained unused INSTANCE WITH arity mismatch caught.
    let sub = "---- MODULE ChainSub ----\nCONSTANT F(_, _)\nOk == TRUE\n====";
    let mid = "---- MODULE ChainMid ----\nCONSTANT A(_)\nS == INSTANCE ChainSub WITH F <- A\nOk == TRUE\n====";
    let top = "---- MODULE ChainTop ----\nM == INSTANCE ChainMid WITH A <- LAMBDA p : p\nOk == M!Ok\n====";
    assert!(
        compile_from_map(
            &[("ChainSub", sub), ("ChainMid", mid), ("ChainTop", top)],
            "ChainTop",
            &[],
        )
        .is_err(),
        "chained unused WITH arity mismatch must be rejected"
    );

    // Sibling binders & dependent second binder using first remain allowed.
    compile_from_map(
        &[(
            "DisjointBindersOk",
            "---- MODULE DisjointBindersOk ----\nVARIABLE x\nInit == x = 0 /\\ (\\E a \\in {0} : a = 0) /\\ (\\E a \\in {1}, b \\in {a} : b = 1)\nNext == x' = x\n====",
        )],
        "DisjointBindersOk",
        &[],
    )
    .expect("disjoint and sequential dependent binders must pass");
}

#[test]
fn round14_temporal_level_checks_and_m8() {
    // R1-H2: Temporal operands in non-temporal ops + mixed Action/Temporal in bool ops rejected.
    for (name, src) in [
        (
            "TempInAdd",
            "---- MODULE TempInAdd ----\nEXTENDS Naturals\nVARIABLE x\nBad == 1 + []TRUE\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "TempInEqUnused",
            "---- MODULE TempInEqUnused ----\nVARIABLE x\nBad == x = []TRUE\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "TempInSubset",
            "---- MODULE TempInSubset ----\nVARIABLE x\nBad == SUBSET []TRUE\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "TempInNeg",
            "---- MODULE TempInNeg ----\nEXTENDS Integers\nVARIABLE x\nBad == -([]TRUE)\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "MixedActTempAnd",
            "---- MODULE MixedActTempAnd ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nBad == []((x' = x) /\\ []TRUE)\n====",
        ),
        (
            "MixedActTempImplies",
            "---- MODULE MixedActTempImplies ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nBad == (x' = x) => []TRUE\n====",
        ),
        // Kills M8_sema_ho_outer_deps (`lower.rs:2976-2984`).
        (
            "HoOuterDepsM8",
            "---- MODULE HoOuterDepsM8 ----\nVARIABLE x\nOuter(a) == LET Inner(G(_)) == G(a) IN Inner(LAMBDA w : w' = w)\nInit == x = 0\nNext == Outer(x')\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must fail level checking"
        );
    }

    // Valid IF with temporal branches and state/\temporal still pass.
    compile_from_map(
        &[(
            "IfAndStateTempOk",
            "---- MODULE IfAndStateTempOk ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nOk1 == IF x = 0 THEN []TRUE ELSE (x' = x)\nOk2 == x = 0 /\\ []TRUE\n====",
        )],
        "IfAndStateTempOk",
        &[],
    )
    .expect("IF with temporal/action branches and State /\\ Temporal must pass");
}

#[test]
fn round15_with_validation_mse6_implicit_std_op_and_selectseq_double_prime() {
    let sub_c = "---- MODULE Sub ----\nCONSTANT c\nOk == TRUE\n====";
    for (name, main_src) in [
        (
            "WithTempBad",
            "---- MODULE WithTempBad ----\nVARIABLE x\nM == INSTANCE Sub WITH c <- [](x' = 1)\nInit == x = 0\nNext == x' = x\n====",
        ),
        (
            "WithHoBad",
            "---- MODULE WithHoBad ----\nEXTENDS Sequences\nVARIABLE x\nM == INSTANCE Sub WITH c <- SelectSeq(<<1>>, 1)\nInit == x = 0\nNext == x' = x\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[("Sub", sub_c), (name, main_src)], name, &[]).is_err(),
            "{name} unused WITH RHS invalid expr must be rejected"
        );
    }

    // Kills MSE6 (lower.rs extern_indices bypass on unused WITH RHS):
    // Unknown identifiers in unused WITH under EXTENDS Ext must register in extern_modules[0].symbols.
    let ext_with = "---- MODULE ExtWith ----\nEXTENDS Ext\nVARIABLE x\nM == INSTANCE Sub WITH c <- NoSuchOp\nInit == x = E\nNext == x' = x\n====";
    let ext_spec = compile_from_map(
        &[("Sub", sub_c), ("ExtWith", ext_with)],
        "ExtWith",
        &["Ext"],
    )
    .expect("lowering unused WITH under extern module registers unresolved symbols");
    assert_eq!(ext_spec.extern_modules.len(), 1);
    let sym_names: Vec<&str> = ext_spec.extern_modules[0]
        .symbols
        .iter()
        .map(|(_, _, n)| n.as_str())
        .collect();
    assert!(
        sym_names.contains(&"NoSuchOp"),
        "expected NoSuchOp in extern symbols, got {sym_names:?}"
    );
    assert!(sym_names.contains(&"E"));

    // B14: implicit INSTANCE binds imported standard operators like `CONSTANT _ + _`.
    let sub_plus = "---- MODULE SubPlus ----\nCONSTANT _ + _\nAdd(a, b) == a + b\n====";
    let main_plus = "---- MODULE MainPlus ----\nEXTENDS Naturals\nVARIABLE x\nM == INSTANCE SubPlus\nInit == x = M!Add(1, 2)\nNext == x' = x\n====";
    compile_from_map(
        &[("SubPlus", sub_plus), ("MainPlus", main_plus)],
        "MainPlus",
        &[],
    )
    .expect("implicit INSTANCE binding parent's imported '+' must succeed");

    // B8/B8b: SelectSeq / SortSeq double-prime level checking + C7d subscript `.field` level rejection.
    for (name, src) in [
        (
            "SelectSeqDoublePrime",
            "---- MODULE SelectSeqDoublePrime ----\nEXTENDS Sequences, Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x /\\ Len(SelectSeq(<<x'>>, LAMBDA a : a' = 1)) >= 0\n====",
        ),
        (
            "SelectSeqDoublePrimeOp",
            "---- MODULE SelectSeqDoublePrimeOp ----\nEXTENDS Sequences, Naturals\nVARIABLE x\nP(z) == z' = 1\nInit == x = 0\nNext == x' = x /\\ Len(SelectSeq(<<x'>>, P)) >= 0\n====",
        ),
        (
            "SortSeqDoublePrime",
            "---- MODULE SortSeqDoublePrime ----\nEXTENDS Sequences, Naturals, TLC\nVARIABLE x\nInit == x = 0\nNext == x' = x /\\ Len(SortSeq(<<x'>>, LAMBDA a, b : a' < b)) >= 0\n====",
        ),
        (
            "SubscriptDotLevelBad",
            "---- MODULE SubscriptDotLevelBad ----\nVARIABLE r\nInit == r = [a |-> 0]\nNext == r' = r\nProp == [][FALSE]_r.a\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, src)], name, &[]).is_err(),
            "{name} must be rejected by sema"
        );
    }

    compile_from_map(
        &[(
            "SelectSeqStateSeqLambdaPrimeOk",
            "---- MODULE SelectSeqStateSeqLambdaPrimeOk ----\nEXTENDS Sequences, Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x /\\ Len(SelectSeq(<<x>>, LAMBDA a : a' = 1)) >= 0\n====",
        )],
        "SelectSeqStateSeqLambdaPrimeOk",
        &[],
    )
    .expect("SelectSeq over state-level sequence with primed lambda arg is valid");
}
