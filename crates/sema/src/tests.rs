use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eistla_ir::{CompiledSpec, HirExpr, InternTable, OpBody, OpDef, OpLevel};

fn unwrap_inst_impl<'a>(spec: &'a CompiledSpec, op: &'a OpDef) -> &'a OpDef {
    if !op.name.contains("!$impl!")
        && let OpBody::Expr(HirExpr::OpCall { op: inner_id, .. }) = &op.body
        && spec.op(*inner_id).name.contains("!$impl!")
    {
        return spec.op(*inner_id);
    }
    op
}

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
EXTENDS Naturals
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
    assert!(
        matches!(ta.body, OpBody::Expr(HirExpr::AngleAction { .. })),
        "<><<Next>>_x must lower directly to HirExpr::AngleAction, got {:?}",
        ta.body
    );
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
CheckHygiene == \\E x \\in {1, 2} : x = c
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
Hyg == INSTANCE SubParam WITH K <- 1, c <- x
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
    let c_fact = unwrap_inst_impl(&spec, spec.find_op("C!Fact").expect("C!Fact"));
    assert_eq!(c_fact.params.len(), 2);
    assert!(c_fact.is_recursive);

    // (b) Hyg!CheckHygiene lowers K <- x inside \\E x to StateVar(x), not quantifier LocalVar.
    let hygx = spec.vars.iter().find(|v| v.name == "x").expect("var x").id;
    let chk = unwrap_inst_impl(
        &spec,
        spec.find_op("Hyg!CheckHygiene").expect("Hyg!CheckHygiene"),
    );
    if let OpBody::Expr(HirExpr::Exists { body, .. }) = &chk.body {
        if let HirExpr::BinOp { lhs, rhs, .. } = body.as_ref() {
            assert!(matches!(lhs.as_ref(), HirExpr::LocalVar { .. }));
            let rhs_inner = match rhs.as_ref() {
                HirExpr::EnabledVar { unprimed, .. } => unprimed.as_ref(),
                other => other,
            };
            assert!(matches!(
                rhs_inner,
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
    let outer_use_mid_impl = unwrap_inst_impl(&spec, outer_use_mid);
    let outer_use_val = spec.find_op("Outer!L!UseVal").expect("Outer!L!UseVal");
    let outer_use_val_impl = unwrap_inst_impl(&spec, outer_use_val);
    assert_eq!(outer_use_val.params.len(), 1);
    assert!(
        matches!(
            outer_use_mid_impl.body,
            OpBody::Expr(HirExpr::BinOp {
                op: eistla_ir::BinOp::Add,
                ref lhs,
                ..
            }) if matches!(
                lhs.as_ref(),
                HirExpr::OpCall { op, args, .. } if *op == outer_use_val_impl.id && args.len() == 1
            )
        ),
        "Outer!UseMid must forward outer implicit parameter into L!UseVal: {:?}",
        outer_use_mid_impl.body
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
    let c_val = unwrap_inst_impl(
        &spec_implicit,
        spec_implicit.find_op("C!Val").expect("C!Val"),
    );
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
    let c_param_val = unwrap_inst_impl(
        &spec_explicit,
        spec_explicit.find_op("CParam!Val").expect("CParam!Val"),
    );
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
EXTENDS Naturals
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
EXTENDS Naturals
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
EXTENDS Naturals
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
    let lex_val = unwrap_inst_impl(
        &lex_spec,
        lex_spec.find_op("Outer!L!Val").expect("Outer!L!Val"),
    );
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
EXTENDS Naturals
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
EXTENDS Naturals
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
    let helper =
        "---- MODULE HelperOp ----\nEXTENDS Naturals\nBad(a, b) == a + b\nGood(a) == a + 1\n====";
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
    let helper =
        "---- MODULE HelperOp ----\nEXTENDS Naturals\nBad(a, b) == a + b\nGood(a) == a + 1\n====";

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
            "---- MODULE SortLetOpArg ----\nEXTENDS Naturals, Sequences, TLC\nBad == SortSeq(<<>>, LET C(a, b) == a <= b IN C)\n====",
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
    let mod_b = "---- MODULE ExtB ----\nEXTENDS Naturals\nFoo == 2\nBar == Foo + 10\n====";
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
        &unwrap_inst_impl(&inst_spec, inst_spec.op(*mfoo_op)).body,
        OpBody::Expr(HirExpr::Int(1))
    ));
    let HirExpr::BinOp { lhs: mbar_lhs, .. } = &iparts[1] else {
        panic!("expected Eq");
    };
    let HirExpr::OpCall { op: mbar_op, .. } = mbar_lhs.as_ref() else {
        panic!("expected OpCall for M!Bar");
    };
    assert!(matches!(
        &unwrap_inst_impl(&inst_spec, inst_spec.op(*mbar_op)).body,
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
            "---- MODULE BoxActOfTemporal ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][ [](x >= 0) ]_x\n====",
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
EXTENDS Naturals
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

    // Disjoint and nested dependent binders remain allowed (while comma-separated dependent domains are rejected like SANY).
    compile_from_map(
        &[(
            "DisjointBindersOk",
            "---- MODULE DisjointBindersOk ----\nVARIABLE x\nInit == x = 0 /\\ (\\E a \\in {0} : a = 0) /\\ (\\E a \\in {1} : \\E b \\in {a} : b = 1)\nNext == x' = x\n====",
        )],
        "DisjointBindersOk",
        &[],
    )
    .expect("disjoint and nested dependent binders must pass");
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

#[test]
fn m1_1_instance_and_local_overridable_flags_match_sany() {
    let leaf = "\
---- MODULE OverLeaf ----
LeafPub == 1
LOCAL LeafSecret == 2
====
";
    let mid = "\
---- MODULE OverMid ----
EXTENDS Naturals, OverLeaf
CONSTANT k
MidOp == k + LeafPub
LOCAL MidLocalInst == INSTANCE OverLeaf
====
";
    let sub = "\
---- MODULE OverSub ----
SubPub == 10
LOCAL SubSecret == 20
N == INSTANCE OverLeaf
====
";
    let ext_mod = "\
---- MODULE OverExt ----
LOCAL HiddenInst == INSTANCE OverLeaf
ExtPub == 30
====
";
    let root = "\
---- MODULE OverRoot ----
EXTENDS Naturals, OverExt
VARIABLE x
M == INSTANCE OverSub
LOCAL LM == INSTANCE OverLeaf
MP(p) == INSTANCE OverMid WITH k <- p
Init == x = M!SubPub + M!N!LeafPub + LM!LeafPub + MP(1)!MidOp + ExtPub
Next == x' = x
====
";
    let spec = compile_from_map(
        &[
            ("OverLeaf", leaf),
            ("OverMid", mid),
            ("OverSub", sub),
            ("OverExt", ext_mod),
            ("OverRoot", root),
        ],
        "OverRoot",
        &[],
    )
    .expect("module graph must compile");

    let find = |name: &str| {
        spec.find_op(name)
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    assert!(find("M!SubPub").overridable, "M!SubPub must be overridable");
    assert!(
        find("M!N!LeafPub").overridable,
        "M!N!LeafPub must be overridable"
    );
    assert!(
        find("LM!LeafPub").overridable,
        "root LOCAL LM!LeafPub must be overridable"
    );
    assert!(find("ExtPub").overridable, "ExtPub must be overridable");
    assert!(
        !find("MP!MidOp").overridable,
        "parameterized MP(p)!MidOp must not be overridable"
    );
    assert!(
        !find("M!LOCAL!SubSecret").overridable,
        "M!LOCAL!SubSecret must be !LOCAL! and non-overridable"
    );
    assert!(
        !find("M!N!LOCAL!LeafSecret").overridable,
        "M!N!LOCAL!LeafSecret must be !LOCAL! and non-overridable"
    );
    assert!(
        spec.find_op("HiddenInst!LeafPub").is_none(),
        "LOCAL INSTANCE in extended module must not expose unprefixed HiddenInst!LeafPub"
    );
    assert!(
        spec.ops
            .iter()
            .any(|o| o.name == "HiddenInst!LOCAL!LeafPub" && !o.overridable),
        "LOCAL INSTANCE in extended module must mark ops !LOCAL! and non-overridable"
    );
}

#[test]
fn m1_1_instance_wrappers_isolate_internal_calls_and_track_module_std_mods() {
    let mod_sub = "\
---- MODULE WrapSub ----
EXTENDS Integers
A == 1
B == A + 1
====
";
    let mod_mid = "\
---- MODULE WrapMid ----
EXTENDS Sequences
S == INSTANCE WrapSub
MidUseA == S!A
====
";
    let mod_local_std = "\
---- MODULE WrapLocalStd ----
LOCAL INSTANCE TLC
Val == 1
====
";
    let mod_root = "\
---- MODULE WrapRoot ----
EXTENDS WrapLocalStd
I == INSTANCE WrapSub
M == INSTANCE WrapMid
MyA == I!A
MyB == I!B
NestedA == M!S!A
NestedB == M!S!B
NestedMid == M!MidUseA
====
";
    let spec = compile_from_map(
        &[
            ("WrapSub", mod_sub),
            ("WrapMid", mod_mid),
            ("WrapLocalStd", mod_local_std),
            ("WrapRoot", mod_root),
        ],
        "WrapRoot",
        &[],
    )
    .expect("WrapRoot must compile");

    let ia = spec.find_op("I!A").expect("I!A wrapper");
    let impl_a = spec.find_op("I!$impl!A").expect("I!$impl!A internal");
    let impl_b = spec.find_op("I!$impl!B").expect("I!$impl!B internal");
    assert!(ia.overridable && impl_a.overridable);
    assert_ne!(ia.id, impl_a.id);
    assert!(matches!(
        ia.body,
        OpBody::Expr(HirExpr::OpCall { op, .. }) if op == impl_a.id
    ));
    assert!(matches!(
        &impl_b.body,
        OpBody::Expr(HirExpr::BinOp { lhs, .. })
            if matches!(lhs.as_ref(), HirExpr::OpCall { op, .. } if *op == impl_a.id)
    ));

    let msa = spec.find_op("M!S!A").expect("M!S!A wrapper");
    let nested_impl_a = spec.find_op("M!S!$impl!A").expect("M!S!$impl!A internal");
    let nested_impl_b = spec.find_op("M!S!$impl!B").expect("M!S!$impl!B internal");
    let mid_use_impl = spec
        .find_op("M!$impl!MidUseA")
        .expect("M!$impl!MidUseA internal");
    assert!(msa.overridable && nested_impl_a.overridable);
    assert_ne!(msa.id, nested_impl_a.id);
    assert!(matches!(
        &nested_impl_b.body,
        OpBody::Expr(HirExpr::BinOp { lhs, .. })
            if matches!(lhs.as_ref(), HirExpr::OpCall { op, .. } if *op == nested_impl_a.id)
    ));
    assert!(matches!(
        mid_use_impl.body,
        OpBody::Expr(HirExpr::OpCall { op, .. }) if op == nested_impl_a.id
    ));

    let std_for = |name: &str| {
        let idx = spec
            .module_names
            .iter()
            .position(|m| m == name)
            .expect("module in module_names");
        &spec.module_std_mods[idx]
    };
    assert_eq!(
        std_for("WrapSub"),
        &vec!["Integers".to_owned(), "Naturals".to_owned()]
    );
    assert_eq!(std_for("WrapMid"), &vec!["Sequences".to_owned()]);
    assert_eq!(std_for("WrapLocalStd"), &vec!["TLC".to_owned()]);
    assert!(
        std_for("WrapRoot").is_empty(),
        "LOCAL INSTANCE TLC in WrapLocalStd must not leak to WrapRoot: {:?}",
        std_for("WrapRoot")
    );
}

#[test]
fn m1_1_param_inst_visible_mods_and_isolated_metadata() {
    let mod_base = "\
---- MODULE VisBase ----
EXTENDS Integers
A == 1
B == A + 1
====
";
    let mod_mid = "\
---- MODULE VisMid ----
EXTENDS VisBase
MidUse == A + 100
====
";
    let mod_mid_inst = "\
---- MODULE VisMidInst ----
EXTENDS Integers
INSTANCE VisBase
MidUse == A + 100
====
";
    let mod_param = "\
---- MODULE ParamSub ----
EXTENDS Integers
CONSTANT P
A == P + 1
B == A + 10
====
";
    let mod_root = "\
---- MODULE VisRoot ----
EXTENDS Integers
INSTANCE VisBase
I1 == INSTANCE ParamSub WITH P <- 1
I2(q) == INSTANCE ParamSub WITH P <- q
M1 == INSTANCE VisMid
M2 == INSTANCE VisMidInst
N == INSTANCE VisBase
====
";
    let spec = compile_from_map(
        &[
            ("VisBase", mod_base),
            ("VisMid", mod_mid),
            ("VisMidInst", mod_mid_inst),
            ("ParamSub", mod_param),
            ("VisRoot", mod_root),
        ],
        "VisRoot",
        &[],
    )
    .expect("VisRoot must compile");

    let mod_idx = |name: &str| {
        spec.module_names
            .iter()
            .position(|m| m == name)
            .expect("module in module_names")
    };
    let base_u16 = u16::try_from(mod_idx("VisBase")).unwrap();
    let vis_mid_idx = mod_idx("VisMid");
    let vis_mid_inst_idx = mod_idx("VisMidInst");
    assert!(
        spec.module_visible_user_mods[vis_mid_idx].contains(&base_u16),
        "EXTENDS VisBase must be visible in VisMid"
    );
    assert!(
        spec.module_visible_user_mods[vis_mid_inst_idx].contains(&base_u16),
        "unnamed INSTANCE VisBase must be visible in VisMidInst"
    );

    let i1_wrap = spec.find_op("I1!A").expect("I1!A");
    let i1_impl = spec.find_op("I1!$impl!A").expect("I1!$impl!A");
    let i2_wrap = spec.find_op("I2!A").expect("I2!A");
    let i2_impl = spec.find_op("I2!$impl!A").expect("I2!$impl!A");
    assert!(i1_wrap.is_inst_wrapper && i1_wrap.inst_isolated);
    assert!(!i1_impl.is_inst_wrapper && i1_impl.inst_isolated);
    assert_eq!(i1_impl.inst_extra_params, 0);
    assert!(i2_wrap.is_inst_wrapper && i2_wrap.inst_isolated);
    assert_eq!(i2_wrap.inst_extra_params, 1);
    assert!(!i2_wrap.overridable);
    assert!(!i2_impl.is_inst_wrapper && i2_impl.inst_isolated);
    assert_eq!(i2_impl.inst_extra_params, 1);
    assert!(!i2_impl.overridable);

    let root_a = spec.find_op("A").expect("unnamed VisBase A");
    let n_impl_a = spec.find_op("N!$impl!A").expect("N!$impl!A");
    let n_wrap_a = spec.find_op("N!A").expect("N!A");
    assert!(!root_a.inst_isolated && !root_a.is_inst_wrapper);
    assert!(!n_impl_a.inst_isolated && !n_impl_a.is_inst_wrapper);
    assert!(n_wrap_a.is_inst_wrapper && !n_wrap_a.inst_isolated);
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_1_iter4_param_wrappers_and_extends_isolation() {
    let mod_base = "\
---- MODULE Iter4Base ----
EXTENDS Integers
A == 1
B == A + 1
====
";
    let mod_sub = "\
---- MODULE Iter4Sub ----
EXTENDS Integers
CONSTANT P
A == P + 1
B == A + 10
====
";
    let mod_mid_ext = "\
---- MODULE Iter4MidExt ----
EXTENDS Iter4Sub
MidOp == A + 100
====
";
    let mod_mid_inst = "\
---- MODULE Iter4MidInst ----
EXTENDS Integers
CONSTANT P
INSTANCE Iter4Sub WITH P <- P
MidOp == A + 100
====
";

    // 1. Unnamed INSTANCE Iter4Base + parameterized I2(q) == INSTANCE Iter4Base wraps I2!A -> I2!$impl!A.
    let root_param_base = "\
---- MODULE Iter4ParamBaseRoot ----
EXTENDS Integers
INSTANCE Iter4Base
I2(q) == INSTANCE Iter4Base
====
";
    let sp1 = compile_from_map(
        &[
            ("Iter4Base", mod_base),
            ("Iter4ParamBaseRoot", root_param_base),
        ],
        "Iter4ParamBaseRoot",
        &[],
    )
    .expect("compile Iter4ParamBaseRoot");
    let i2_wrap = sp1.find_op("I2!A").expect("I2!A wrapper");
    let i2_impl = sp1.find_op("I2!$impl!A").expect("I2!$impl!A");
    assert!(i2_wrap.is_inst_wrapper);
    assert!(!i2_wrap.overridable);
    assert_eq!(i2_wrap.inst_extra_params, 1);
    assert!(!i2_wrap.inst_isolated);
    assert!(!i2_impl.is_inst_wrapper);
    assert!(!i2_impl.overridable);
    assert_eq!(i2_impl.inst_extra_params, 1);
    assert!(!i2_impl.inst_isolated);

    // 2. Direct/transitive EXTENDS Iter4Sub (with CONSTANT P) leaves I == INSTANCE Iter4Sub un-isolated,
    // while unnamed INSTANCE Iter4Sub WITH P <- 1 keeps I isolated.
    let root_ext_sub = "\
---- MODULE Iter4ExtSubRoot ----
EXTENDS Integers, Iter4Sub
I == INSTANCE Iter4Sub WITH P <- 2
I2(q) == INSTANCE Iter4Sub WITH P <- q
====
";
    let sp2 = compile_from_map(
        &[("Iter4Sub", mod_sub), ("Iter4ExtSubRoot", root_ext_sub)],
        "Iter4ExtSubRoot",
        &[],
    )
    .expect("compile Iter4ExtSubRoot");
    assert!(!sp2.find_op("I!$impl!A").expect("I!$impl!A").inst_isolated);
    assert!(!sp2.find_op("I!A").expect("I!A").inst_isolated);
    assert!(!sp2.find_op("I2!$impl!A").expect("I2!$impl!A").inst_isolated);

    let root_ext_mid = "\
---- MODULE Iter4ExtMidRoot ----
EXTENDS Integers, Iter4MidExt
I == INSTANCE Iter4Sub WITH P <- 2
====
";
    let sp3 = compile_from_map(
        &[
            ("Iter4Sub", mod_sub),
            ("Iter4MidExt", mod_mid_ext),
            ("Iter4ExtMidRoot", root_ext_mid),
        ],
        "Iter4ExtMidRoot",
        &[],
    )
    .expect("compile Iter4ExtMidRoot");
    assert!(!sp3.find_op("I!$impl!A").expect("I!$impl!A").inst_isolated);

    let root_ext_mid_inst = "\
---- MODULE Iter4ExtMidInstRoot ----
EXTENDS Integers, Iter4MidInst
I == INSTANCE Iter4Sub WITH P <- 2
====
";
    let sp4 = compile_from_map(
        &[
            ("Iter4Sub", mod_sub),
            ("Iter4MidInst", mod_mid_inst),
            ("Iter4ExtMidInstRoot", root_ext_mid_inst),
        ],
        "Iter4ExtMidInstRoot",
        &[],
    )
    .expect("compile Iter4ExtMidInstRoot");
    assert!(sp4.find_op("I!$impl!A").expect("I!$impl!A").inst_isolated);

    let root_unnamed_sub = "\
---- MODULE Iter4UnnamedSubRoot ----
EXTENDS Integers
INSTANCE Iter4Sub WITH P <- 1
I == INSTANCE Iter4Sub WITH P <- 2
====
";
    let sp5 = compile_from_map(
        &[
            ("Iter4Sub", mod_sub),
            ("Iter4UnnamedSubRoot", root_unnamed_sub),
        ],
        "Iter4UnnamedSubRoot",
        &[],
    )
    .expect("compile Iter4UnnamedSubRoot");
    assert!(sp5.find_op("I!$impl!A").expect("I!$impl!A").inst_isolated);
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_2_submodules_named_assume_theorems_func_defs_and_let_instance() {
    // 1. Submodule lexical snapshot + non-leakage without EXTENDS/INSTANCE + WITH rejection on inherited parent params.
    let sub_src = "\
Preamble prose ? ;
---- MODULE OuterSubTest ----
EXTENDS Naturals
CONSTANT C
Earlier == C + 1
---- MODULE SubA ----
UseEarlier == Earlier + 1
====
---- MODULE SubB ----
EXTENDS SubA
UseSubA == UseEarlier + 1
====
Later == 99
---- MODULE SubBadLater ----
TryLater == Later
====
M == INSTANCE SubB
Check == M!UseSubA
====
";
    let sp = compile_from_map(&[("OuterSubTest", sub_src)], "OuterSubTest", &[])
        .expect("OuterSubTest compiles");
    assert!(sp.find_op("M!UseSubA").is_some());
    assert!(sp.find_op("UseEarlier").is_none());

    let bad_leak = "\
---- MODULE LeakTest ----
---- MODULE Sub ----
Secret == 1
====
Bad == Secret
====
";
    assert!(compile_from_map(&[("LeakTest", bad_leak)], "LeakTest", &[]).is_err());

    let bad_later_ref = "\
---- MODULE BadLater ----
---- MODULE Sub ----
Bad == Later
====
Later == 1
I == INSTANCE Sub
Use == I!Bad
====
";
    assert!(compile_from_map(&[("BadLater", bad_later_ref)], "BadLater", &[]).is_err());

    let bad_with_inherited = "\
---- MODULE BadWithInherited ----
CONSTANT C
---- MODULE Sub ----
A == C + 1
====
I == INSTANCE Sub WITH C <- 5
Use == I!A
====
";
    assert!(
        compile_from_map(
            &[("BadWithInherited", bad_with_inherited)],
            "BadWithInherited",
            &[]
        )
        .is_err()
    );

    // 2. Named ASSUME scoping (root + EXTENDS -> assumes; INSTANCEd -> scoped op only, NOT assumes); AXIOM/THEOREM do NOT enter assumes; ASSUME/PROVE -> UnrunnableTheorem.
    let inst_mod = "\
---- MODULE InstAssumeMod ----
EXTENDS Naturals
ASSUME InstAsm == 1 = 2
AXIOM InstAx == 1 = 3
THEOREM InstThm == 1 = 1
LEMMA SeqThm == ASSUME TRUE PROVE FALSE
====
";
    let root_asm = "\
---- MODULE RootAssumeMod ----
EXTENDS Naturals
ASSUME RootAsm == 1 = 1
AXIOM RootAx == 1 = 2
THEOREM RootThm == 1 = 2
  PROOF OBVIOUS
I == INSTANCE InstAssumeMod
Use == I!InstAsm /\\ I!InstAx /\\ I!InstThm /\\ RootAsm /\\ RootAx /\\ RootThm
====
";
    let sp_asm = compile_from_map(
        &[("InstAssumeMod", inst_mod), ("RootAssumeMod", root_asm)],
        "RootAssumeMod",
        &[],
    )
    .expect("RootAssumeMod compiles");
    assert_eq!(sp_asm.assumes.len(), 1, "only RootAsm must be in assumes");
    assert!(sp_asm.find_op("I!InstAsm").is_some());
    assert!(sp_asm.find_op("I!$impl!InstAsm").is_some());

    let unrunnable_use = "\
---- MODULE UnrunnableUse ----
LEMMA SeqThm == ASSUME TRUE PROVE FALSE
Bad == SeqThm
====
";
    assert!(compile_from_map(&[("UnrunnableUse", unrunnable_use)], "UnrunnableUse", &[]).is_err());

    // 3. FuncDef lowering: non-recursive finite -> FuncCtor, self-recursive -> RecFunc, self-domain rejected.
    let func_src = "\
---- MODULE FuncLower ----
EXTENDS Naturals
Fin[x \\in 1..3] == x + 1
Rec[x \\in Nat] == IF x = 0 THEN 1 ELSE x * Rec[x - 1]
LetTest == LET f[x \\in 1..2] == x
               g[x \\in 0..2] == IF x = 0 THEN 0 ELSE g[x - 1] + 1
           IN f[1] + g[2]
====
";
    let sp_fn =
        compile_from_map(&[("FuncLower", func_src)], "FuncLower", &[]).expect("FuncLower compiles");
    assert!(matches!(
        sp_fn.find_op("Fin").unwrap().body,
        OpBody::Expr(HirExpr::FuncCtor { .. })
    ));
    assert!(matches!(
        sp_fn.find_op("Rec").unwrap().body,
        OpBody::Expr(HirExpr::RecFunc { .. })
    ));

    let bad_self_dom = "\
---- MODULE BadSelfDom ----
f[x \\in f] == x
====
";
    assert!(compile_from_map(&[("BadSelfDom", bad_self_dom)], "BadSelfDom", &[]).is_err());

    // 4. LET INSTANCE + local capture + aliased stdlib INSTANCE (TLC does NOT export Nat!).
    let let_sub = "\
---- MODULE LetSub ----
EXTENDS Naturals
CONSTANT K
Val == K + 10
====
";
    let let_root = "\
---- MODULE LetInstRoot ----
EXTENDS Naturals
Use(x) == LET M(p) == INSTANCE LetSub WITH K <- x + p
              N == INSTANCE Naturals
              T == INSTANCE TLC
          IN N!+(M(2)!Val, 1)
====
";
    let sp_let = compile_from_map(
        &[("LetSub", let_sub), ("LetInstRoot", let_root)],
        "LetInstRoot",
        &[],
    )
    .expect("LetInstRoot compiles");
    assert!(sp_let.find_op("Use").is_some());

    let bad_tlc_nat = "\
---- MODULE BadTlcNat ----
T == INSTANCE TLC
Bad == T!Nat
====
";
    assert!(compile_from_map(&[("BadTlcNat", bad_tlc_nat)], "BadTlcNat", &[]).is_err());
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_2_challenger_c1_through_c9_regression_checks() {
    // C1: Aliased stdlib INSTANCE marks std_inst_isolated; user INSTANCE with EXTENDS Naturals does not.
    let sub_iso = "\
---- MODULE SubIsoC1 ----
EXTENDS Naturals
CONSTANT K
INat == INSTANCE Naturals
AddTwo(a, b) == a + b + K
AddIso(a, b) == INat!+(a, b) + K
====
";
    let root_c1 = "\
---- MODULE RootC1 ----
EXTENDS Naturals
N == INSTANCE Naturals
SI == INSTANCE SubIsoC1 WITH K <- 10
A(a, b) == N!+(a, b) + SI!AddTwo(a, b) + SI!AddIso(a, b)
====
";
    let sp_c1 = compile_from_map(&[("SubIsoC1", sub_iso), ("RootC1", root_c1)], "RootC1", &[])
        .expect("RootC1 compiles");
    assert!(sp_c1.find_op("N!$impl!+").unwrap().std_inst_isolated);
    assert!(!sp_c1.find_op("N!+").unwrap().std_inst_isolated);
    assert!(!sp_c1.find_op("SI!$impl!AddTwo").unwrap().std_inst_isolated);

    // C2: I!-.(5) and R!-.(3) compile, while N!-.(5) fails.
    let c2_ok = "\
---- MODULE C2Ok ----
I == INSTANCE Integers
R == INSTANCE Reals
A == I!-.(5)
B == R!-.(3)
====
";
    compile_from_map(&[("C2Ok", c2_ok)], "C2Ok", &[]).expect("C2Ok compiles");
    let c2_nat_bad = "\
---- MODULE C2NatBad ----
N == INSTANCE Naturals
A == N!-.(5)
====
";
    assert!(compile_from_map(&[("C2NatBad", c2_nat_bad)], "C2NatBad", &[]).is_err());

    // C3: Uninstantiated submodules are semantically validated without leaking vars/assumes/ops.
    let c3_bad = "\
---- MODULE C3Bad ----
---- MODULE Sub1 ----
Bad == UnknownOp
====
A == 1
====
";
    assert!(compile_from_map(&[("C3Bad", c3_bad)], "C3Bad", &[]).is_err());
    let c3_bad_lvl = "\
---- MODULE C3BadLvl ----
VARIABLE x
---- MODULE Sub1 ----
Bad == x''
====
A == 1
====
";
    assert!(compile_from_map(&[("C3BadLvl", c3_bad_lvl)], "C3BadLvl", &[]).is_err());
    let c3_ok = "\
---- MODULE C3Ok ----
---- MODULE Sub1 ----
EXTENDS Naturals
CONSTANT K
VARIABLE y
ASSUME 1 = 2
Op == K + y
====
---- MODULE Sub2 ----
EXTENDS Sub1
Op2 == Op + 1
====
VARIABLE x
Init == x = 1
====
";
    let sp_c3 = compile_from_map(&[("C3Ok", c3_ok)], "C3Ok", &[]).expect("C3Ok compiles");
    assert_eq!(sp_c3.vars.len(), 1);
    assert_eq!(sp_c3.constants, [] as [eistla_ir::ConstDecl; 0]);
    assert_eq!(sp_c3.assumes, [] as [eistla_ir::AssumeDef; 0]);

    // C4: 1-arg tuple-pattern FuncDef rejects 2-arg call, while 1-arg tuple, FuncCtor, and multi-arg FuncDef succeed.
    let c4_bad = "\
---- MODULE C4Bad ----
EXTENDS Naturals
p[<<a, b>> \\in {<<1, 2>>}] == a * b
Val == p[1, 2]
====
";
    assert!(compile_from_map(&[("C4Bad", c4_bad)], "C4Bad", &[]).is_err());
    let c4_let_bad = "\
---- MODULE C4LetBad ----
EXTENDS Naturals
Val == LET lp[<<a, b>> \\in {<<1, 2>>}] == a * b IN lp[1, 2]
====
";
    assert!(compile_from_map(&[("C4LetBad", c4_let_bad)], "C4LetBad", &[]).is_err());
    let c4_3_2_bad = "\
---- MODULE C4ThreeTwoBad ----
EXTENDS Naturals
g[a \\in {1}, b \\in {2}, c \\in {3}] == a + b + c
Val == g[1, 2]
====
";
    assert!(compile_from_map(&[("C4ThreeTwoBad", c4_3_2_bad)], "C4ThreeTwoBad", &[]).is_err());
    let c4_ok = "\
---- MODULE C4Ok ----
EXTENDS Naturals
p[<<a, b>> \\in {<<1, 2>>}] == a * b
g[a \\in {1}, b \\in {2}] == a + b
f == [<<a, b>> \\in {<<1, 2>>} |-> a * b]
VARIABLE v
Apply(fn) == fn[1, 2]
Val == p[<<1, 2>>] + g[1, 2] + g[<<1, 2>>] + f[1, 2] + v[1, 2] + Apply(p)
====
";
    assert!(compile_from_map(&[("C4Ok", c4_ok)], "C4Ok", &[]).is_ok());

    // C4-res: Recursive self-call inside tuple-pattern FuncDef (`p[a - 1, b]`) compiles at module and LET level,
    // while external `p[1, 2]` remains rejected.
    let c4_rec_ok = "\
---- MODULE C4RecOk ----
EXTENDS Naturals
p[<<a, b>> \\in {<<1, 2>>, <<0, 2>>}] == IF a = 0 THEN 1 ELSE p[a - 1, b]
Val == p[<<1, 2>>] + (LET lp[<<a, b>> \\in {<<1, 2>>, <<0, 2>>}] == IF a = 0 THEN 1 ELSE lp[a - 1, b] IN lp[<<1, 2>>])
====
";
    assert!(compile_from_map(&[("C4RecOk", c4_rec_ok)], "C4RecOk", &[]).is_ok());
    let c4_rec_ext_bad = "\
---- MODULE C4RecExtBad ----
EXTENDS Naturals
p[<<a, b>> \\in {<<1, 2>>, <<0, 2>>}] == IF a = 0 THEN 1 ELSE p[a - 1, b]
Val == p[1, 2]
====
";
    assert!(compile_from_map(&[("C4RecExtBad", c4_rec_ext_bad)], "C4RecExtBad", &[]).is_err());

    // C5: Dependent domains in FuncDef & FuncCtor fail with unknown identifier.
    let c5_def = "\
---- MODULE C5Def ----
EXTENDS Naturals
f[a \\in 1..3, b \\in 1..a] == a + b
====
";
    assert!(compile_from_map(&[("C5Def", c5_def)], "C5Def", &[]).is_err());
    let c5_ctor = "\
---- MODULE C5Ctor ----
EXTENDS Naturals
g == [a \\in 1..3, b \\in 1..a |-> a + b]
====
";
    assert!(compile_from_map(&[("C5Ctor", c5_ctor)], "C5Ctor", &[]).is_err());

    // C7: Semantic errors in THEOREM/LEMMA/AXIOM are never swallowed into UnrunnableTheorem.
    for bad_thm in [
        "---- MODULE C7Named ----\nTHEOREM Bad == UnknownOp\n====",
        "---- MODULE C7Anon ----\nTHEOREM UnknownOp\n====",
        "---- MODULE C7Arity ----\nF(a) == a\nTHEOREM Bad == F(1, 2)\n====",
        "---- MODULE C7Lvl ----\nVARIABLE x\nTHEOREM Bad == x''\n====",
        "---- MODULE C7Seq ----\nTHEOREM T == ASSUME NEW x, UnknownOp PROVE x = x\n====",
        "---- MODULE C7NewSet ----\nTHEOREM T == ASSUME NEW x \\in UnknownSet PROVE x = x\n====",
    ] {
        assert!(
            compile_from_map(&[("C7", bad_thm)], "C7", &[]).is_err(),
            "must reject bad theorem:\n{bad_thm}"
        );
    }
    let c7_ok = "\
---- MODULE C7Ok ----
EXTENDS Naturals
THEOREM Unb == \\A x : x = x
THEOREM Seq == ASSUME NEW x \\in Nat PROVE x = x
====
";
    compile_from_map(&[("C7Ok", c7_ok)], "C7Ok", &[]).expect("C7Ok compiles");

    // C9: Non-constant module CONSTANT substitution level checks (fixed, parameterized, LET, implicit, HO).
    let with_var = "\
---- MODULE WithVarC9 ----
EXTENDS Naturals
CONSTANT C
VARIABLE v
Step == v' = v + C
JustV == v = 0
NoPrime == v = C
====
";
    let with_var_ho = "\
---- MODULE WithVarHoC9 ----
EXTENDS Naturals
CONSTANT F(_)
VARIABLE v
Step == v' = F(v)
====
";
    let no_var = "\
---- MODULE NoVarC9 ----
EXTENDS Naturals
CONSTANT K
Val(z) == K + z
====
";
    for bad_c9 in [
        "---- MODULE C9Mod ----\nEXTENDS Naturals\nVARIABLE v, x\nM(a) == INSTANCE WithVarC9 WITH C <- a\nNext == M(x + 1)!Step\n====",
        "---- MODULE C9Let ----\nEXTENDS Naturals\nVARIABLE v, x\nNext == LET M(a) == INSTANCE WithVarC9 WITH C <- a IN M(x + 1)!Step\n====",
        "---- MODULE C9Indirect ----\nEXTENDS Naturals\nVARIABLE v, x\nM(a) == INSTANCE WithVarC9 WITH C <- a\nOp(y) == M(y)!Step\nNext == Op(x + 1)\n====",
        "---- MODULE C9Fixed ----\nEXTENDS Naturals\nVARIABLE v, x\nM == INSTANCE WithVarC9 WITH C <- x + 1\nNext == M!Step\n====",
        "---- MODULE C9ImplicitVar ----\nEXTENDS Naturals\nVARIABLE v, C\nM == INSTANCE WithVarC9\nNext == M!Step\n====",
        "---- MODULE C9HoState ----\nEXTENDS Naturals\nVARIABLE v, x\nStateOp(a) == a + x\nM == INSTANCE WithVarHoC9 WITH F <- StateOp\nNext == M!Step\n====",
        "---- MODULE C9VarPrimeFixed ----\nEXTENDS Naturals\nVARIABLE x\nM == INSTANCE WithVarC9 WITH C <- 1, v <- x'\nNext == M!NoPrime\n====",
        "---- MODULE C9VarPrimeParam ----\nEXTENDS Naturals\nVARIABLE x\nM(a, u) == INSTANCE WithVarC9 WITH C <- a, v <- u\nNext == M(1, x')!NoPrime\n====",
        "---- MODULE C9VarPrimeLet ----\nEXTENDS Naturals\nVARIABLE x\nNext == LET M(a, u) == INSTANCE WithVarC9 WITH C <- a, v <- u IN M(1, x')!NoPrime\n====",
        "---- MODULE C9VarPrimeImplicit ----\nEXTENDS Naturals\nVARIABLE x\nv == x'\nM == INSTANCE WithVarC9 WITH C <- 1\nNext == M!NoPrime\n====",
    ] {
        let mname = bad_c9
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        assert!(
            compile_from_map(
                &[
                    ("WithVarC9", with_var),
                    ("WithVarHoC9", with_var_ho),
                    ("NoVarC9", no_var),
                    (mname, bad_c9),
                ],
                mname,
                &[],
            )
            .is_err(),
            "must reject C9 level violation in {mname}"
        );
    }
    let c9_ok = "\
---- MODULE C9Ok ----
EXTENDS Naturals
VARIABLE v, x
M(a) == INSTANCE WithVarC9 WITH C <- a
M2(a, u) == INSTANCE WithVarC9 WITH C <- a, v <- u
M3 == INSTANCE WithVarC9 WITH C <- 1, v <- x + 1
L(p) == INSTANCE NoVarC9 WITH K <- x + p
Next == M(1)!Step /\\ M(x + 1)!JustV /\\ M2(1, x + 1)!NoPrime /\\ M3!NoPrime /\\ L(1)!Val(2) > 0
====
";
    assert!(
        compile_from_map(
            &[
                ("WithVarC9", with_var),
                ("NoVarC9", no_var),
                ("C9Ok", c9_ok)
            ],
            "C9Ok",
            &[],
        )
        .is_ok()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_3_operators_externals_reals_temporal_unbounded_and_extends_parity() {
    // 1. User-defined `-.` without `Integers` vs blocked when `Integers` IS extended; `^+`, `^*`, `^#`.
    let user_unary_ok = "\
---- MODULE M13UserUnary ----
-. z == z
x ^+ == x
x ^* == x
x ^# == x
Op(F(_)) == F(5)
Sub(x) == -.(x)
A == - 5 = -. (5) /\\ Op(-.) = 5 /\\ 5^+ = 5 /\\ 5^* = 5 /\\ 5^# = 5 /\\ Op(^+) = 5
====
";
    compile_from_map(&[("M13UserUnary", user_unary_ok)], "M13UserUnary", &[])
        .expect("user -. and ^+/^*/^# without Integers must compile");

    let redef_neg_with_int = "\
---- MODULE BadRedefNeg ----
EXTENDS Integers
-. z == z
====
";
    assert!(compile_from_map(&[("BadRedefNeg", redef_neg_with_int)], "BadRedefNeg", &[]).is_err());

    let undef_postfix = "\
---- MODULE BadUndefPostfix ----
A == 1^+
====
";
    assert!(
        compile_from_map(
            &[("BadUndefPostfix", undef_postfix)],
            "BadUndefPostfix",
            &[]
        )
        .is_err()
    );

    // 2. Parameterized operators in external modules + unused `Real` literal without `EXTENDS Reals`.
    let ext_mod = "\
---- MODULE M13Ext ----
EXTENDS Naturals
RECURSIVE Fact(_)
Fact(n) == IF n = 0 THEN 1 ELSE n * Fact(n - 1)
Add2(a, b) == a + b
Tbl[n \\in 1..3] == n * 2
ConstVal == 42
RealUnused == 1.5
====
";
    let main_ext = "\
---- MODULE M13ExtMain ----
EXTENDS Naturals
UnusedReal == 0.25
M == INSTANCE M13Ext
Ok == M!Fact(4) = 24 /\\ M!Add2(3, 4) = 7 /\\ M!Tbl[2] = 4 /\\ M!ConstVal = 42
====
";
    let compiled_ext = compile_from_map(
        &[("M13ExtMain", main_ext), ("M13Ext", ext_mod)],
        "M13ExtMain",
        &[],
    )
    .expect("parameterized module ops and unused Real must compile");
    let intern = eistla_ir::InternTable::default();
    let extern_defs = crate::lower_extern_module(ext_mod, "M13Ext", &compiled_ext, &intern)
        .expect("lower_extern_module with RECURSIVE, parameterized OpDef, FuncDef must succeed");
    assert!(extern_defs.iter().any(|(name, _)| name == "ConstVal"));
    assert!(extern_defs.iter().any(|(name, _)| name == "Tbl"));
    assert!(!extern_defs.iter().any(|(name, _)| name == "Add2"));

    // 3. `\cdot`, `-+->`, `\EE`, `\AA` level checks matching SANY.
    let temp_ok = "\
---- MODULE M13TempOk ----
EXTENDS Naturals
VARIABLE x
Act == x' = x + 1
Prop1 == [][Act \\cdot Act]_x
Prop2 == (x = 0) -+-> (x = 1)
Prop3 == \\EE y : [][y' = x]_<<x, y>>
Prop4 == \\AA y : (y = 0) => TRUE
====
";
    compile_from_map(&[("M13TempOk", temp_ok)], "M13TempOk", &[])
        .expect("valid \\cdot, -+->, \\EE, \\AA must compile");

    for (name, bad) in [
        (
            "BadCdotTemporal",
            "---- MODULE BadCdotTemporal ----\nVARIABLE x\nProp == ([] (x = 0)) \\cdot (x' = x)\n====",
        ),
        (
            "BadWhilePlusActionL",
            "---- MODULE BadWhilePlusActionL ----\nVARIABLE x\nProp == (x' = x) -+-> (x = 0)\n====",
        ),
        (
            "BadWhilePlusActionR",
            "---- MODULE BadWhilePlusActionR ----\nVARIABLE x\nProp == (x = 0) -+-> (x' = x)\n====",
        ),
        (
            "BadTempExistsAction",
            "---- MODULE BadTempExistsAction ----\nVARIABLE x\nProp == \\EE y : x' = y\n====",
        ),
        (
            "BadTempForallAction",
            "---- MODULE BadTempForallAction ----\nVARIABLE x\nProp == \\AA y : x' = y\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, bad)], name, &[]).is_err(),
            "{name} should fail level check"
        );
    }

    // 4. Lazy unbounded CHOOSE / \A / \E succeed outside theorems, while SetFilter/SetMap/FuncCtor/FuncDef reject unbounded.
    let lazy_unbounded_ok = "\
---- MODULE M13LazyUnbounded ----
Faded == CHOOSE c : c \\notin {\"r\", \"b\"}
UnbAll == \\A x : x = x
UnbEx == \\E x, y : x = y
====
";
    let compiled_unb = compile_from_map(
        &[("M13LazyUnbounded", lazy_unbounded_ok)],
        "M13LazyUnbounded",
        &[],
    )
    .expect("lazy unbounded CHOOSE/\\A/\\E must lower cleanly");
    assert!(compiled_unb.ops.iter().any(|op| op.name == "Faded"));

    for (name, bad) in [
        (
            "BadUnbFilter",
            "---- MODULE BadUnbFilter ----\nF == {x : x = 1}\n====",
        ),
        (
            "BadUnbFuncCtor",
            "---- MODULE BadUnbFuncCtor ----\nF == [x |-> x]\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, bad)], name, &[]).is_err(),
            "{name} should fail"
        );
    }

    // 5. Strict EXTENDS enforcement & non-transitivity of TLC/Sequences/FiniteSets.
    for (name, bad) in [
        ("NoExtPlus", "---- MODULE NoExtPlus ----\nA == 1 + 2\n===="),
        (
            "NoExtMinus",
            "---- MODULE NoExtMinus ----\nA == 1 - 2\n====",
        ),
        (
            "NoExtSeq",
            "---- MODULE NoExtSeq ----\nA == <<1>> \\o <<2>>\n====",
        ),
        ("NoExtTlc", "---- MODULE NoExtTlc ----\nA == 1 :> 2\n===="),
        (
            "TlcNotTransNat",
            "---- MODULE TlcNotTransNat ----\nEXTENDS TLC\nA == 1 + 2\n====",
        ),
        (
            "SeqInstNotNat",
            "---- MODULE SeqInstNotNat ----\nS == INSTANCE Sequences\nA == S!Nat\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, bad)], name, &[]).is_err(),
            "{name} must fail EXTENDS enforcement"
        );
    }

    // 6. Tuple binder duplicate-identifier checks & C4-res-rec.
    for (name, bad) in [
        (
            "DupTupleInner",
            "---- MODULE DupTupleInner ----\nA == \\E <<a, a>> \\in {<<1, 2>>} : TRUE\n====",
        ),
        (
            "DupTupleAcross",
            "---- MODULE DupTupleAcross ----\nA == \\A a \\in {1}, <<a, b>> \\in {<<1, 2>>} : TRUE\n====",
        ),
        (
            "C4ResRec",
            "---- MODULE C4ResRec ----\nEXTENDS Naturals\nRECURSIVE p[_]\np[<<a, b>> \\in {<<0, 1>>, <<1, 1>>}] == IF a = 0 THEN 1 ELSE p[a - 1, b]\n====",
        ),
        (
            "C5DepComma",
            "---- MODULE C5DepComma ----\nEXTENDS Naturals\nA == \\E a \\in {1}, b \\in {a} : b = 1\n====",
        ),
    ] {
        assert!(
            compile_from_map(&[(name, bad)], name, &[]).is_err(),
            "{name} must be rejected in sema"
        );
    }

    // 7. C9-res-outer usage-sensitivity:
    //    - When `v` is NEVER referenced inside `SubNoUseV`, `Outer(x')` succeeds matching SANY.
    //    - When `v` IS referenced inside `SubUseV` (`UseV == v = 1`), `Outer(x')` fails even if `IN TRUE` or `IN M!OnlyC`.
    //    - Direct `M == INSTANCE SubNoUseV WITH v <- x'` still fails matching SANY.
    let sub_no_use_v = "\
---- MODULE SubNoUseV ----
CONSTANT C
VARIABLE v
OnlyC == C = 1
====
";
    let sub_use_v = "\
---- MODULE SubUseV ----
CONSTANT C
VARIABLE v
OnlyC == C = 1
UseV == v = 1
====
";
    for (name, src) in [
        (
            "C9OuterUnusedTrueOk",
            "---- MODULE C9OuterUnusedTrueOk ----\nVARIABLE x\nOuter(u) == LET M == INSTANCE SubNoUseV WITH C <- 1, v <- u IN TRUE\nInit == x = 0\nNext == Outer(x') /\\ x' = x\n====",
        ),
        (
            "C9OuterUnusedOnlyCOk",
            "---- MODULE C9OuterUnusedOnlyCOk ----\nVARIABLE x\nOuter(u) == LET M == INSTANCE SubNoUseV WITH C <- 1, v <- u IN M!OnlyC\nInit == x = 0\nNext == Outer(x') /\\ x' = x\n====",
        ),
    ] {
        assert!(
            compile_from_map(
                &[
                    ("SubNoUseV", sub_no_use_v),
                    ("SubUseV", sub_use_v),
                    (name, src),
                ],
                name,
                &[],
            )
            .is_ok(),
            "{name} must compile when target module never references v"
        );
    }
    for (name, src) in [
        (
            "C9OuterUsedTrueBad",
            "---- MODULE C9OuterUsedTrueBad ----\nVARIABLE x\nOuter(u) == LET M == INSTANCE SubUseV WITH C <- 1, v <- u IN TRUE\nInit == x = 0\nNext == Outer(x') /\\ x' = x\n====",
        ),
        (
            "C9OuterUsedOnlyCBad",
            "---- MODULE C9OuterUsedOnlyCBad ----\nVARIABLE x\nOuter(u) == LET M == INSTANCE SubUseV WITH C <- 1, v <- u IN M!OnlyC\nInit == x = 0\nNext == Outer(x') /\\ x' = x\n====",
        ),
        (
            "C9OuterUsedUseVBad",
            "---- MODULE C9OuterUsedUseVBad ----\nVARIABLE x\nOuter(u) == LET M == INSTANCE SubUseV WITH C <- 1, v <- u IN M!UseV\nInit == x = 0\nNext == Outer(x') /\\ x' = x\n====",
        ),
        (
            "C9DirectUnusedVarPrimeBad",
            "---- MODULE C9DirectUnusedVarPrimeBad ----\nVARIABLE x\nM == INSTANCE SubNoUseV WITH C <- 1, v <- x'\nInit == x = 0\nNext == M!OnlyC /\\ x' = x\n====",
        ),
    ] {
        assert!(
            compile_from_map(
                &[
                    ("SubNoUseV", sub_no_use_v),
                    ("SubUseV", sub_use_v),
                    (name, src),
                ],
                name,
                &[],
            )
            .is_err(),
            "{name} must be rejected in sema"
        );
    }
}

#[test]
fn m2_1_bags_user_infix_isolation_and_std_mods() {
    // 1. Without Bags, user-defined (+) and (-) still lower cleanly as OpCalls.
    let user_src = "---- MODULE UserCircled ----\nEXTENDS Naturals\na (+) b == a + b\na (-) b == a - b\nInit == (1 (+) 2) = 3 /\\ (5 (-) 2) = 3\n====";
    let user_spec = compile_from_map(&[("UserCircled", user_src)], "UserCircled", &[]).unwrap();
    assert!(!user_spec.module_std_mods[0].contains(&"Bags".to_owned()));

    // 2. Bags transitively exports TLC, NOT Naturals.
    let bags_tlc_src =
        "---- MODULE BagsTlc ----\nEXTENDS Bags\nInit == PrintT(EmptyBag) /\\ TRUE\n====";
    assert!(compile_from_map(&[("BagsTlc", bags_tlc_src)], "BagsTlc", &[]).is_ok());

    let bags_no_nat_src = "---- MODULE BagsNoNat ----\nEXTENDS Bags\nInit == 1 + 2 = 3\n====";
    assert!(compile_from_map(&[("BagsNoNat", bags_no_nat_src)], "BagsNoNat", &[]).is_err());

    // 3. Bags rejects redefining (+), (-), \sqsubseteq.
    let bags_dup_src =
        "---- MODULE BagsDup ----\nEXTENDS Bags\na (+) b == a\nInit == (1 (+) 2) = 1\n====";
    assert!(compile_from_map(&[("BagsDup", bags_dup_src)], "BagsDup", &[]).is_err());

    // 4. RealTime injects `now` when undeclared and exports Reals/Integers/Naturals.
    let rt_src = "---- MODULE RtAutoNow ----\nEXTENDS RealTime\nVARIABLE x\nInit == x = 0 /\\ now = 0\nNext == UNCHANGED <<x, now>>\nSpec == Init /\\ [][Next]_<<x, now>> /\\ RTBound(Next, <<x, now>>, 0, 1)\n====";
    let rt_spec = compile_from_map(&[("RtAutoNow", rt_src)], "RtAutoNow", &[]).unwrap();
    assert!(rt_spec.vars.iter().any(|v| v.name == "now"));
    assert!(rt_spec.module_std_mods[0].contains(&"Reals".to_owned()));

    // 5. Local .tla takes precedence over fallback TransitiveClosure when present on disk.
    let tc_local = "---- MODULE TransitiveClosure ----\nWarshall(R) == R\n====";
    let root_tc =
        "---- MODULE UseLocalTc ----\nEXTENDS TransitiveClosure\nInv == Warshall({1}) = {1}\n====";
    let tc_spec = compile_from_map(
        &[("TransitiveClosure", tc_local), ("UseLocalTc", root_tc)],
        "UseLocalTc",
        &[],
    )
    .unwrap();
    assert!(
        tc_spec
            .module_names
            .iter()
            .any(|n| n == "TransitiveClosure")
    );
}

#[test]
fn m2_2_1_all_embedded_modules_compile() {
    let modules = [
        "Folds",
        "FiniteSetsExt",
        "BagsExt",
        "Functions",
        "SequencesExt",
        "Relation",
        "Bitwise",
        "Combinatorics",
        "DyadicRationals",
        "VectorClocks",
        "Graphs",
        "UndirectedGraphs",
        "HTML",
        "Quorum",
        "DifferentialEquations",
        "FiniteSetsExtTheorems",
        "FoldsTheorems",
        "FunctionTheorems",
        "GraphTheorems",
        "QuorumTheorems",
        "SequencesExtTheorems",
        "FiniteSetsExtTheorems_proofs",
        "FoldsTheorems_proofs",
        "FunctionTheorems_proofs",
        "GraphTheorems_proofs",
        "SequencesExtTheorems_proofs",
    ];
    for m in modules {
        let src = format!(
            "---- MODULE Root ----\nEXTENDS {m}\nCONSTANT x\nInit == x = 0\nNext == x' = x\n===="
        );
        let spec = compile_from_map(&[("Root", src.as_str())], "Root", &[])
            .unwrap_or_else(|err| panic!("module {m} failed to compile: {err}"));
        assert!(
            spec.module_names.iter().any(|n| n == m),
            "expected {m} in compiled module_names, got {:?}",
            spec.module_names
        );
    }
}

#[test]
fn m2_2_1_local_instance_visibility_does_not_leak() {
    // BagsExt uses LOCAL INSTANCE for Integers/Bags/FiniteSets/Naturals/Sequences/Folds/TLC
    let bags_ok = "\
---- MODULE BagsOk ----
EXTENDS BagsExt
ASSUME BagAdd([x \\in {1} |-> 2], 1)[1] = 3
====";
    compile_from_map(&[("BagsOk", bags_ok)], "BagsOk", &[]).expect("BagsExt exports BagAdd");

    for (name, body) in [
        (
            "BagsLeakSetToBag",
            "EXTENDS BagsExt\nASSUME SetToBag({1}) = <<>>",
        ),
        (
            "BagsLeakCardinality",
            "EXTENDS BagsExt\nASSUME Cardinality({1}) = 1",
        ),
        ("BitwiseLeakNat", "EXTENDS Bitwise\nASSUME 1 \\in Nat"),
        (
            "DyadicLeakInt",
            "EXTENDS DyadicRationals\nASSUME 1 \\in Int",
        ),
        (
            "UndirectedLeakGraphs",
            "EXTENDS UndirectedGraphs\nASSUME Cardinality({1}) = 1",
        ),
        ("HtmlLeakSeq", "EXTENDS HTML\nASSUME Len(<<1>>) = 1"),
    ] {
        let src = format!("---- MODULE {name} ----\n{body}\n====");
        let err = compile_from_map(&[(name, src.as_str())], name, &[]).expect_err(&format!(
            "{name} should fail due to LOCAL INSTANCE isolation"
        ));
        let msg = err.to_string();
        assert!(
            msg.contains("Unknown") || msg.contains("Undefined") || msg.contains("operator"),
            "unexpected error for {name}: {msg}"
        );
    }
}

#[test]
fn m2_2_1_sequences_ext_and_tlc_ext_embedded_not_shadowed_by_local_files() {
    let root = "\
---- MODULE ShadowTest ----
EXTENDS SequencesExt, TLCExt
ASSUME Snoc(3, <<1, 2>>) = <<1, 2, 3>>
ASSUME Contains(<<1, 2>>, 2)
ASSUME TLCDefer(1) = 1
====";
    let fake_seq_ext = "\
---- MODULE SequencesExt ----
Snoc(s, e) == s
Contains(s, e) == FALSE
====";
    let fake_tlc_ext = "\
---- MODULE TLCExt ----
TLCDefer(x) == 999
====";
    let spec = compile_from_map(
        &[
            ("ShadowTest", root),
            ("SequencesExt", fake_seq_ext),
            ("TLCExt", fake_tlc_ext),
        ],
        "ShadowTest",
        &[],
    )
    .expect("embedded SequencesExt/TLCExt must take precedence over local files");
    let dbg = format!("{spec:?}");
    assert!(
        dbg.contains("Contains"),
        "expected embedded SequencesExt Contains builtin"
    );
    assert!(
        dbg.contains("TLCDefer"),
        "expected embedded TLCDefer builtin"
    );
}

#[test]
fn m2_2_1_bitwise_ho_ops_and_graphs_undirected_instance_isolation() {
    let src = "\
---- MODULE BitwiseAndGraphs ----
EXTENDS FiniteSetsExt, Bitwise
G == INSTANCE Graphs
U == INSTANCE UndirectedGraphs
ASSUME FoldSet(&, 7, {3, 5}) = 1
ASSUME FoldSet(|, 0, {1, 2}) = 3
ASSUME FoldSet(^^, 0, {1, 3}) = 2
ASSUME G!AreConnectedIn(1, 2, G!EmptyGraph) = FALSE
ASSUME U!AreConnectedIn(1, 2, [node |-> {}, edge |-> {}]) = FALSE
ASSUME G!IsStronglyConnected(G!EmptyGraph) = TRUE
ASSUME U!ConnectedComponents([node |-> {}, edge |-> {}]) = {}
====";
    let spec = compile_from_map(&[("BitwiseAndGraphs", src)], "BitwiseAndGraphs", &[])
        .expect("Bitwise HO ops and Graphs/UndirectedGraphs INSTANCE isolation should compile");
    let dbg = format!("{spec:?}");
    assert!(dbg.contains("BitwiseAnd"), "expected BitwiseAnd");
    assert!(dbg.contains("BitwiseOr"), "expected BitwiseOr");
    assert!(dbg.contains("BitwiseXor"), "expected BitwiseXor");
    assert!(
        dbg.contains("GraphsAreConnectedIn"),
        "expected GraphsAreConnectedIn"
    );
    assert!(
        dbg.contains("UndirectedAreConnectedIn"),
        "expected UndirectedAreConnectedIn"
    );
    assert!(
        dbg.contains("GraphsIsStronglyConnected"),
        "expected GraphsIsStronglyConnected"
    );
    assert!(
        dbg.contains("UndirectedConnectedComponents"),
        "expected UndirectedConnectedComponents"
    );
}

#[test]
fn m2_2_1_ho_validator_rejects_wrong_arity_and_non_constant_assume() {
    let bad_arity = "\
---- MODULE BadArity ----
EXTENDS FiniteSetsExt
Unary(a) == a
ASSUME FoldSet(Unary, 0, {1, 2}) = 0
====";
    let err = compile_from_map(&[("BadArity", bad_arity)], "BadArity", &[])
        .expect_err("unary op passed to binary FoldSet slot should fail");
    assert!(
        err.to_string().contains("arity") || err.to_string().contains('2'),
        "unexpected arity error: {err}"
    );

    let bad_level = "\
---- MODULE BadLevel ----
EXTENDS FiniteSetsExt
VARIABLE x
StepOp(a, b) == IF x' = a THEN b ELSE a
ASSUME FoldSet(StepOp, 0, {1, 2}) = 0
====";
    let err = compile_from_map(&[("BadLevel", bad_level)], "BadLevel", &[])
        .expect_err("action-level op in ASSUME FoldSet should fail level check");
    assert!(
        err.to_string().to_lowercase().contains("level")
            || err.to_string().contains("Constant")
            || err.to_string().contains("ASSUME"),
        "unexpected level error: {err}"
    );
}

#[test]
fn m2_2_1_remediation_theorems_diff_eq_and_html_signatures() {
    // 1. Verify transitive EXTENDS on *Theorems modules
    for (name, src) in [
        (
            "ThmFin",
            "---- MODULE ThmFin ----\nEXTENDS FiniteSetsExtTheorems\nASSUME -1 \\in Int /\\ Cardinality({1}) = 1\n====",
        ),
        (
            "ThmFolds",
            "---- MODULE ThmFolds ----\nEXTENDS FoldsTheorems\nASSUME Cardinality({1, 2}) = 2\n====",
        ),
        (
            "ThmFn",
            "---- MODULE ThmFn ----\nEXTENDS FunctionTheorems\nASSUME -1 \\in Int /\\ Cardinality({1}) = 1\n====",
        ),
        (
            "ThmGraph",
            "---- MODULE ThmGraph ----\nEXTENDS GraphTheorems\nASSUME <<1>> \\in Seq({1})\n====",
        ),
        (
            "ThmQuorum",
            "---- MODULE ThmQuorum ----\nEXTENDS QuorumTheorems\nASSUME -1 \\in Int /\\ Cardinality({1}) = 1\n====",
        ),
    ] {
        compile_from_map(&[(name, src)], name, &[])
            .unwrap_or_else(|e| panic!("{name} failed to compile: {e}"));
    }

    // 2. Verify all 6 SequencesExtTheorems operators + Integers EXTENDS compile
    let seq_thm = "\
---- MODULE SeqThmTest ----
EXTENDS SequencesExtTheorems
MyDef(g, s) == Len(s)
ASSUME -1 \\in Int
ASSUME StrictPrefixesDetermineDef({1}, MyDef)
ASSUME StrictSuffixesDetermineDef({1}, MyDef)
ASSUME TailInductiveDefHypothesis(<<>>, {1}, 0, MyDef)
ASSUME TailInductiveDefConclusion(<<>>, {1}, 0, MyDef)
ASSUME FrontInductiveDefHypothesis(<<>>, {1}, 0, MyDef)
ASSUME FrontInductiveDefConclusion(<<>>, {1}, 0, MyDef)
====";
    compile_from_map(&[("SeqThmTest", seq_thm)], "SeqThmTest", &[])
        .expect("SequencesExtTheorems 6 operators and Integers EXTENDS must compile");

    // 3. Verify DifferentialEquations Integrate arity-0 D compiles and LOCAL helpers do not leak
    let de_ok = "\
---- MODULE DEOk ----
EXTENDS DifferentialEquations
CONSTANTS D
ASSUME Integrate(D, 0, 1, <<1>>) = <<1>>
====";
    compile_from_map(&[("DEOk", de_ok)], "DEOk", &[])
        .expect("DifferentialEquations Integrate with arity-0 D must compile");

    for leaked in [
        "PosReal",
        "OpenInterval(0, 1)",
        "ClosedInterval(0, 1)",
        "Nbhd(0, 1)",
        "IsFirstDeriv(0, 0)",
        "IsDeriv(1, 0, 0)",
    ] {
        let de_leak = format!(
            "---- MODULE DELeak ----\nEXTENDS DifferentialEquations\nASSUME {leaked} = 0\n===="
        );
        compile_from_map(&[("DELeak", de_leak.as_str())], "DELeak", &[]).expect_err(&format!(
            "DifferentialEquations helper `{leaked}` must not leak"
        ));
    }

    // 4. Verify all 25 HTML operators compile with exact arities and JoinSeq stays LOCAL
    let html_ok = "\
---- MODULE HtmlAllOps ----
EXTENDS HTML
ASSUME HTMLFill(\"a %x\", << <<\"%x\", \"b\">> >>) # \"\"
ASSUME HTMLAttribute(\"color\", \"red\") # \"\"
ASSUME HTMLClass(\".c\", <<\"a\">>) # \"\"
ASSUME HTMLDefaultStyle # \"\"
ASSUME HTMLStyleSheet(<<\".c {}\">>) # \"\"
ASSUME HTMLScriptFile(\"a.js\") # \"\"
ASSUME HTMLScript(<<\"x\">>) # \"\"
ASSUME HTMLLink(\"a.css\", \"stylesheet\") # \"\"
ASSUME HTMLHeader(\"t\", <<\"l\">>, <<\"c\">>) # \"\"
ASSUME HTMLBody(\"b\") # \"\"
ASSUME HTMLDocument(\"h\", \"b\", <<\"s\">>) # \"\"
ASSUME HTMLFrame(\"f\", <<\"c\">>) # \"\"
ASSUME HTMLGridContainer(\"g\", <<\"c\">>, <<\"k\">>) # \"\"
ASSUME HTMLBox(\"b\", <<\"c\">>, \"s\", <<\"k\">>) # \"\"
ASSUME HTMLCircle(\"ci\", <<\"c\">>, \"s\", <<\"k\">>) # \"\"
ASSUME HTMLText(\"t\", \"hi\") # \"\"
ASSUME HTMLSVG(\"s\", \"0 0 1 1\", \"st\", \"c\") # \"\"
ASSUME HTMLSize(\"1\", \"2\") # \"\"
ASSUME HTMLNewLine # \"\"
ASSUME HTMLFlexCenterAttributes # \"\"
ASSUME HTMLJSLineElems(\"a\", \"b\") # \"\"
ASSUME HTMLJSLine(\"a\", \"b\", \"red\", \"2\") # \"\"
ASSUME HTMLJSLineDash(\"a\", \"b\", \"blue\", \"3\") # \"\"
ASSUME HTMLJSKeyListener(<<\"h\">>) # \"\"
ASSUME HTMLJSNavigationKey(\"N\", \"u\") # \"\"
====";
    compile_from_map(&[("HtmlAllOps", html_ok)], "HtmlAllOps", &[])
        .expect("all 25 HTML operators must compile with exact arities");

    let html_leak = "---- MODULE HtmlLeakJoin ----\nEXTENDS HTML\nASSUME JoinSeq(<<\"a\">>, \" \") = \"a\"\n====";
    compile_from_map(&[("HtmlLeakJoin", html_leak)], "HtmlLeakJoin", &[])
        .expect_err("HTML!JoinSeq must stay LOCAL");
}

#[test]
fn m2_2_2_stdlib_modules_visibility_and_ho_arities() {
    // 1. All new M2.2.2 standard modules compile cleanly together.
    let all_src = "\
---- MODULE M222All ----
EXTENDS Integers, Sequences, TLC, TLCExt, Json, CBOR, IOUtils, CSV, SVG, GraphViz, Statistics, ShiViz
CONSTANT MV
ASSUME AssertEq(1, 1)
ASSUME AssertError(\"err\", AssertEq(1, 2))
ASSUME TLCNoOp(1) = 1
ASSUME TLCGetOrDefault(\"k\", 0) = 0
ASSUME TLCCache(1 + 2, {}) = 3
ASSUME ToJson([a |-> 1]) = \"{\\\"a\\\":1}\"
ASSUME FromCBOR(ToCBOR(MV)) = MV
ASSUME atoi(\"42\") = 42
ASSUME zeroPadN(7, 3) = \"007\"
ASSUME SVGElemToString(Circle(1, 2, 3, <<\"fill\", \"red\">>)) # \"\"
ASSUME NodeOfRingNetwork(0, 0, 10, 1, 4) \\in [x : Int, y : Int]
ASSUME NodesOfDirectedMultiGraph([node |-> {1, 2}, edge |-> {<<1, 2>>}], [n \\in {1, 2} |-> [w |-> 10, h |-> 10]], [a |-> 1]) \\in [ {1, 2} -> [x : Int, y : Int] ]
ASSUME PointOnLine(<<0, 0>>, <<10, 10>>, 5) \\in [x : Int, y : Int]
ASSUME DotDiGraph([node |-> {1, 2}, edge |-> {<<1, 2>>}], LAMBDA n : ToString(n), LAMBDA e : \"e\") # \"\"
ASSUME ChiSquare(<<10, 10>>, <<10, 10>>, \"0.05\")
ASSUME Host = _TETrace
ASSUME Clock = _TEPosition
====";
    compile_from_map(&[("M222All", all_src)], "M222All", &[])
        .expect("all M2.2.2 stdlib modules and ShiViz->Toolbox re-exports must compile");

    // 2. Non-local INSTANCE Toolbox inside ShiViz re-exports _TETrace and _TEPosition,
    //    while plain EXTENDS GraphViz does not expose Toolbox.
    let gv_no_tb = "\
---- MODULE GvNoTb ----
EXTENDS GraphViz
ASSUME _TETrace = <<>>
====";
    compile_from_map(&[("GvNoTb", gv_no_tb)], "GvNoTb", &[])
        .expect_err("GraphViz LOCAL INSTANCE Toolbox must NOT leak _TETrace");

    // 3. GraphViz!DotDiGraph enforces arity-1 lambdas for VL(_) and EL(_).
    let bad_ho = "\
---- MODULE BadDotArity ----
EXTENDS GraphViz
ASSUME DotDiGraph([node |-> {1}, edge |-> {}], LAMBDA x, y : \"v\", LAMBDA e : \"e\") = \"\"
====";
    compile_from_map(&[("BadDotArity", bad_ho)], "BadDotArity", &[])
        .expect_err("DotDiGraph must reject arity-2 VL lambda");

    // 4. Local-aliased INSTANCE inside embedded module (SVG's LOCAL IO == INSTANCE IOUtils)
    //    exposes IOUtils!Serialize on IO! while keeping IO local to SVG.
    let svg_local_io = "\
---- MODULE SvgLocalIo ----
EXTENDS SVG
ASSUME SVGSerialize(Circle(0, 0, 5, <<>>), \"frame_\", 0)
====";
    compile_from_map(&[("SvgLocalIo", svg_local_io)], "SvgLocalIo", &[])
        .expect("SVGSerialize referencing LOCAL IO == INSTANCE IOUtils must compile");
    let svg_leak_io = "\
---- MODULE SvgLeakIo ----
EXTENDS SVG
ASSUME IO!atoi(\"1\") = 1
====";
    compile_from_map(&[("SvgLeakIo", svg_leak_io)], "SvgLeakIo", &[])
        .expect_err("SVG LOCAL IO alias must not leak to callers");
}

#[test]
fn tier1_sema_use_hide_and_nested_tuple_binders() {
    let use_hide_src = "\
---- MODULE SemaUseHide ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
USE == 42
LEMMA TRUE
USE TRUE
HIDE DEF Init
====
";
    let compiled = compile_from_map(&[("SemaUseHide", use_hide_src)], "SemaUseHide", &[])
        .expect("standalone USE/HIDE must lower cleanly");
    assert!(compiled.find_op("USE").is_some());

    let nested_src = "\
---- MODULE SemaNested ----
EXTENDS Naturals
S == {<<1, <<2, <<3, 4>>>>>>}
f[<<a, <<b, c>>>> \\in {<<1, <<2, 3>>>>}] == a + b + c
Ok ==
    /\\ \\E <<a, <<b, <<c, d>>>>>> \\in S : a + b + c + d = 10
    /\\ {a + b + c : <<a, <<b, c>>>> \\in {<<1, <<2, 3>>>>}} = {6}
    /\\ {<<a, <<b, c>>>> \\in {<<1, <<2, 3>>>>} : a < b} # {}
    /\\ [<<a, <<b, c>>>> \\in {<<1, <<2, 3>>>>} |-> a * b * c][<<1, <<2, 3>>>>] = 6
    /\\ (CHOOSE <<a, <<b, c>>>> \\in {<<1, <<2, 3>>>>} : c = 3) = <<1, <<2, 3>>>>
    /\\ f[<<1, <<2, 3>>>>] = 6
====
";
    let nested_spec = compile_from_map(&[("SemaNested", nested_src)], "SemaNested", &[])
        .expect("nested tuple binders must lower cleanly");
    let ok_op = nested_spec.find_op("Ok").expect("Ok op");
    assert!(matches!(
        &ok_op.body,
        OpBody::Expr(HirExpr::And(items, _))
            if matches!(
                &items[0],
                HirExpr::Exists { binders, .. }
                    if matches!(&binders[0].pattern, eistla_ir::BinderPattern::NestedTuple(_))
            )
    ));

    let dup_src = "\
---- MODULE SemaNestedDup ----
Bad == \\E <<a, <<b, a>>>> \\in {} : TRUE
====
";
    compile_from_map(&[("SemaNestedDup", dup_src)], "SemaNestedDup", &[])
        .expect_err("duplicate variable inside nested tuple binder must fail");
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_unnamed_instance_wrapper_module_and_isolation() {
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Naturals
CONSTANT P
SubOpP == P + 1
SubUse == SubOpP + 100
====
";
    let mid_unnamed = "\
---- MODULE MidUnnamed ----
EXTENDS Naturals
INSTANCE SubWithP WITH P <- 10
MidDirect == SubOpP
MidIndirect == SubUse
====
";
    let main_ext = "\
---- MODULE MainExtMid ----
EXTENDS Naturals, MidUnnamed
N == INSTANCE SubWithP WITH P <- 20
VARIABLE x
Init == x = MidDirect * 1000 + MidIndirect + N!SubOpP
Next == x' = x
====
";
    let sp_ext = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidUnnamed", mid_unnamed),
            ("MainExtMid", main_ext),
        ],
        "MainExtMid",
        &[],
    )
    .expect("MainExtMid must compile");
    let mod_idx = |spec: &eistla_ir::CompiledSpec, name: &str| {
        u16::try_from(
            spec.module_names
                .iter()
                .position(|m| m == name)
                .expect("module present"),
        )
        .unwrap()
    };
    let sub_wrap = sp_ext.find_op("SubOpP").expect("unnamed wrapper SubOpP");
    let sub_impl = sp_ext
        .find_op("$inst0!$impl!SubOpP")
        .expect("internal $inst0!$impl!SubOpP");
    let n_wrap = sp_ext.find_op("N!SubOpP").expect("N!SubOpP");
    assert!(sub_wrap.is_inst_wrapper && !sub_wrap.inst_isolated && sub_wrap.overridable);
    assert_eq!(sub_wrap.module.0, mod_idx(&sp_ext, "MidUnnamed"));
    assert!(!sub_impl.is_inst_wrapper && sub_impl.inst_isolated);
    assert_eq!(sub_impl.module.0, mod_idx(&sp_ext, "SubWithP"));
    assert!(n_wrap.is_inst_wrapper && n_wrap.inst_isolated);
    assert_eq!(n_wrap.module.0, mod_idx(&sp_ext, "SubWithP"));

    // Direct unnamed LOCAL INSTANCE in root module keeps wrapper module = MainSelfLoc and inst_isolated = true.
    let main_self_loc = "\
---- MODULE MainSelfLoc ----
EXTENDS Naturals
LOCAL INSTANCE SubWithP WITH P <- 10
VARIABLE x
Init == x = SubOpP * 1000 + SubUse
Next == x' = x
====
";
    let sp_loc = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainSelfLoc", main_self_loc)],
        "MainSelfLoc",
        &[],
    )
    .expect("MainSelfLoc must compile");
    let loc_wrap = sp_loc.find_op("SubOpP").expect("local unnamed SubOpP");
    assert!(loc_wrap.is_inst_wrapper && loc_wrap.inst_isolated && loc_wrap.overridable);
    assert_eq!(loc_wrap.module.0, mod_idx(&sp_loc, "MainSelfLoc"));

    // Named M == INSTANCE MidUnnamed preserves an intermediate MidUnnamed-owned wrapper for SubOpP.
    let main_named_mid = "\
---- MODULE MainNamedMid ----
EXTENDS Naturals
M == INSTANCE MidUnnamed
VARIABLE x
Init == x = M!MidDirect + M!MidIndirect
Next == x' = x
====
";
    let sp_named = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidUnnamed", mid_unnamed),
            ("MainNamedMid", main_named_mid),
        ],
        "MainNamedMid",
        &[],
    )
    .expect("MainNamedMid must compile");
    let m_wrap = sp_named.find_op("M!SubOpP").expect("M!SubOpP");
    let m_mid_wrap = sp_named.find_op("M!$impl!SubOpP").expect("M!$impl!SubOpP");
    let m_leaf_impl = sp_named
        .find_op("M!$inst0!$impl!SubOpP")
        .expect("M!$inst0!$impl!SubOpP");
    assert_eq!(m_wrap.module.0, mod_idx(&sp_named, "MidUnnamed"));
    assert_eq!(m_mid_wrap.module.0, mod_idx(&sp_named, "MidUnnamed"));
    assert!(!m_mid_wrap.inst_isolated && m_mid_wrap.is_inst_wrapper);
    assert_eq!(m_leaf_impl.module.0, mod_idx(&sp_named, "SubWithP"));
    assert!(m_leaf_impl.inst_isolated && !m_leaf_impl.is_inst_wrapper);
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_mid_local_instance_and_let_instance_isolation() {
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Naturals
CONSTANT P
LOCAL LocalSub == 1
SubOpP == P + 1
SubUse == SubOpP + 100
SubUseLoc == LocalSub + 200
====
";
    let mid_loc = "\
---- MODULE MidLoc ----
EXTENDS Naturals
LOCAL INSTANCE SubWithP WITH P <- 10
MidLocDirect == SubOpP
MidLocIndirect == SubUse
====
";
    let main_loc_ext = "\
---- MODULE MainLocExt ----
EXTENDS Naturals, MidLoc
VARIABLE x
Init == x = <<MidLocDirect, MidLocIndirect>>
Next == x' = x
====
";
    let sp_loc_ext = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidLoc", mid_loc),
            ("MainLocExt", main_loc_ext),
        ],
        "MainLocExt",
        &[],
    )
    .expect("MainLocExt must compile");
    let mod_idx = |spec: &eistla_ir::CompiledSpec, name: &str| {
        u16::try_from(
            spec.module_names
                .iter()
                .position(|m| m == name)
                .expect("module present"),
        )
        .unwrap()
    };
    assert!(
        sp_loc_ext.find_op("SubOpP").is_none(),
        "MidLoc's LOCAL INSTANCE must not export bare SubOpP via EXTENDS"
    );
    let mid_loc_wrap = sp_loc_ext
        .find_op("MidLoc!LOCAL!SubOpP")
        .expect("MidLoc!LOCAL!SubOpP");
    let mid_loc_impl = sp_loc_ext
        .find_op("$inst0!$impl!SubOpP")
        .expect("$inst0!$impl!SubOpP");
    assert!(
        mid_loc_wrap.is_inst_wrapper && mid_loc_wrap.inst_isolated && !mid_loc_wrap.overridable
    );
    assert_eq!(mid_loc_wrap.module.0, mod_idx(&sp_loc_ext, "MidLoc"));
    assert!(
        !mid_loc_impl.is_inst_wrapper && mid_loc_impl.inst_isolated && mid_loc_impl.overridable
    );
    assert_eq!(mid_loc_impl.module.0, mod_idx(&sp_loc_ext, "SubWithP"));

    let main_loc_sees = "\
---- MODULE MainLocSees ----
EXTENDS Naturals, MidLoc
VARIABLE x
Init == x = SubOpP
Next == x' = x
====
";
    compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidLoc", mid_loc),
            ("MainLocSees", main_loc_sees),
        ],
        "MainLocSees",
        &[],
    )
    .expect_err("MainLocSees must not see MidLoc's LOCAL INSTANCE SubOpP");

    let main_named_mid_loc = "\
---- MODULE MainNamedMidLoc ----
EXTENDS Naturals
M == INSTANCE MidLoc
VARIABLE x
Init == x = <<M!MidLocDirect, M!MidLocIndirect>>
Next == x' = x
====
";
    let sp_named_loc = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidLoc", mid_loc),
            ("MainNamedMidLoc", main_named_mid_loc),
        ],
        "MainNamedMidLoc",
        &[],
    )
    .expect("MainNamedMidLoc must compile");
    let m_loc_wrap = sp_named_loc
        .find_op("M!LOCAL!SubOpP")
        .expect("M!LOCAL!SubOpP");
    let m_loc_impl = sp_named_loc
        .find_op("M!$inst0!$impl!SubOpP")
        .expect("M!$inst0!$impl!SubOpP");
    assert!(m_loc_wrap.is_inst_wrapper && m_loc_wrap.inst_isolated && !m_loc_wrap.overridable);
    assert_eq!(m_loc_wrap.module.0, mod_idx(&sp_named_loc, "MidLoc"));
    assert!(!m_loc_impl.is_inst_wrapper && m_loc_impl.inst_isolated && m_loc_impl.overridable);
    assert_eq!(m_loc_impl.module.0, mod_idx(&sp_named_loc, "SubWithP"));

    let main_let_inst = "\
---- MODULE MainLetInst ----
EXTENDS Naturals
VARIABLE x
Val == LET M == INSTANCE SubWithP WITH P <- 10 IN <<M!SubOpP, M!SubUse, M!SubUseLoc>>
Init == x = Val
Next == x' = x
====
";
    let sp_let = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainLetInst", main_let_inst)],
        "MainLetInst",
        &[],
    )
    .expect("MainLetInst must compile");
    let let_wrap = sp_let
        .find_op("$let_inst0!M!SubOpP")
        .expect("$let_inst0!M!SubOpP");
    let let_impl = sp_let
        .find_op("$let_inst0!M!$impl!SubOpP")
        .expect("$let_inst0!M!$impl!SubOpP");
    let let_local = sp_let
        .find_op("$let_inst0!M!LOCAL!LocalSub")
        .expect("$let_inst0!M!LOCAL!LocalSub");
    assert!(let_wrap.is_inst_wrapper && let_wrap.inst_isolated);
    assert_eq!(let_wrap.module.0, mod_idx(&sp_let, "SubWithP"));
    assert!(!let_impl.is_inst_wrapper && let_impl.inst_isolated && let_impl.overridable);
    assert_eq!(let_impl.module.0, mod_idx(&sp_let, "SubWithP"));
    assert!(!let_local.is_inst_wrapper && let_local.inst_isolated && !let_local.overridable);
    assert_eq!(let_local.module.0, mod_idx(&sp_let, "SubWithP"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_let_nested_instance_and_plain_let_wrappers() {
    let base_def = "\
---- MODULE BaseDef ----
EXTENDS Naturals
A == 1
B == A + 10
F(x) == A + x
====
";
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Naturals
CONSTANT P
SubOpP == P + 1
SubUse == SubOpP + 100
====
";
    let mid1 = "\
---- MODULE Mid1 ----
EXTENDS Naturals
INSTANCE SubWithP WITH P <- 10
MidDirect == SubOpP
MidIndirect == SubUse
====
";
    let mid2 = "\
---- MODULE Mid2 ----
EXTENDS Mid1
Mid2Direct == MidDirect
Mid2Indirect == MidIndirect
====
";
    let mid_loc = "\
---- MODULE MidLoc ----
EXTENDS Naturals
LOCAL INSTANCE SubWithP WITH P <- 10
MidLocDirect == SubOpP
MidLocIndirect == SubUse
====
";
    let main_let_nested = "\
---- MODULE MainLetNested ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE Mid1 IN <<M!MidDirect, M!MidIndirect, M!SubOpP, M!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_let_mid2 = "\
---- MODULE MainLetMid2 ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE Mid2 IN <<M!Mid2Direct, M!Mid2Indirect, M!SubOpP, M!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_let_mid_loc = "\
---- MODULE MainLetMidLoc ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE MidLoc IN <<M!MidLocDirect, M!MidLocIndirect>>
Init == x = Val
Next == x' = x
====
";
    let main_let_base = "\
---- MODULE MainLetBase ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE BaseDef IN <<M!A, M!B, M!F(5)>>
Init == x = Val
Next == x' = x
====
";
    let mod_idx = |spec: &eistla_ir::CompiledSpec, name: &str| {
        u16::try_from(
            spec.module_names
                .iter()
                .position(|m| m == name)
                .expect("module present"),
        )
        .unwrap()
    };

    let sp_nested = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("Mid1", mid1),
            ("MainLetNested", main_let_nested),
        ],
        "MainLetNested",
        &[],
    )
    .expect("MainLetNested must compile");
    let nested_outer_sub = sp_nested
        .find_op("$let_inst0!M!SubOpP")
        .expect("$let_inst0!M!SubOpP");
    let nested_mid_sub = sp_nested
        .find_op("$let_inst0!M!$impl!SubOpP")
        .expect("$let_inst0!M!$impl!SubOpP");
    let nested_leaf_sub = sp_nested
        .find_op("$let_inst0!M!$inst1!$impl!SubOpP")
        .expect("$let_inst0!M!$inst1!$impl!SubOpP");
    let nested_mid_dir = sp_nested
        .find_op("$let_inst0!M!$impl!MidDirect")
        .expect("$let_inst0!M!$impl!MidDirect");
    assert!(nested_outer_sub.is_inst_wrapper && !nested_outer_sub.inst_isolated);
    assert!(nested_mid_sub.is_inst_wrapper && !nested_mid_sub.inst_isolated);
    assert_eq!(nested_mid_sub.module.0, mod_idx(&sp_nested, "Mid1"));
    assert!(!nested_leaf_sub.is_inst_wrapper && nested_leaf_sub.inst_isolated);
    assert_eq!(nested_leaf_sub.module.0, mod_idx(&sp_nested, "SubWithP"));
    assert!(!nested_mid_dir.is_inst_wrapper && !nested_mid_dir.inst_isolated);
    assert_eq!(nested_mid_dir.module.0, mod_idx(&sp_nested, "Mid1"));

    let sp_mid2 = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("Mid1", mid1),
            ("Mid2", mid2),
            ("MainLetMid2", main_let_mid2),
        ],
        "MainLetMid2",
        &[],
    )
    .expect("MainLetMid2 must compile");
    let mid2_outer_sub = sp_mid2
        .find_op("$let_inst0!M!SubOpP")
        .expect("$let_inst0!M!SubOpP");
    let mid2_leaf_sub = sp_mid2
        .find_op("$let_inst0!M!$inst1!$impl!SubOpP")
        .expect("$let_inst0!M!$inst1!$impl!SubOpP");
    assert!(mid2_outer_sub.is_inst_wrapper);
    assert!(!mid2_leaf_sub.is_inst_wrapper && mid2_leaf_sub.inst_isolated);

    let sp_mid_loc = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidLoc", mid_loc),
            ("MainLetMidLoc", main_let_mid_loc),
        ],
        "MainLetMidLoc",
        &[],
    )
    .expect("MainLetMidLoc must compile");
    let loc_wrap = sp_mid_loc
        .find_op("$let_inst0!M!LOCAL!SubOpP")
        .expect("$let_inst0!M!LOCAL!SubOpP");
    let loc_leaf = sp_mid_loc
        .find_op("$let_inst0!M!$inst1!$impl!SubOpP")
        .expect("$let_inst0!M!$inst1!$impl!SubOpP");
    let loc_dir = sp_mid_loc
        .find_op("$let_inst0!M!$impl!MidLocDirect")
        .expect("$let_inst0!M!$impl!MidLocDirect");
    assert!(loc_wrap.is_inst_wrapper && loc_wrap.inst_isolated && !loc_wrap.overridable);
    assert_eq!(loc_wrap.module.0, mod_idx(&sp_mid_loc, "MidLoc"));
    assert!(!loc_leaf.is_inst_wrapper && loc_leaf.inst_isolated && loc_leaf.overridable);
    assert!(!loc_dir.is_inst_wrapper && !loc_dir.inst_isolated && loc_dir.overridable);

    let sp_base = compile_from_map(
        &[("BaseDef", base_def), ("MainLetBase", main_let_base)],
        "MainLetBase",
        &[],
    )
    .expect("MainLetBase must compile");
    let base_outer_a = sp_base.find_op("$let_inst0!M!A").expect("$let_inst0!M!A");
    let base_impl_a = sp_base
        .find_op("$let_inst0!M!$impl!A")
        .expect("$let_inst0!M!$impl!A");
    assert!(base_outer_a.is_inst_wrapper && !base_outer_a.inst_isolated);
    assert!(!base_impl_a.is_inst_wrapper && !base_impl_a.inst_isolated && base_impl_a.overridable);
    assert_eq!(base_impl_a.module.0, mod_idx(&sp_base, "BaseDef"));
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_let_s_param_sub_inst_and_level_gated_wrappers() {
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Naturals
CONSTANT P
SubOpP == P + 1
SubUse == SubOpP + 100
====
";
    let mid_with_s = "\
---- MODULE MidWithS ----
EXTENDS Naturals
S(q) == INSTANCE SubWithP WITH P <- q
MidSDir == S(10)!SubOpP
====
";
    let mid_with_named_sub = "\
---- MODULE MidWithNamedSub ----
EXTENDS Naturals
S == INSTANCE SubWithP WITH P <- 10
MidSDir == S!SubOpP
====
";
    let main_let_s = "\
---- MODULE MainLetS ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE MidWithS IN <<M!MidSDir, M!S(10)!SubOpP, M!S(10)!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_let_param = "\
---- MODULE MainLetParam ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M(q) == INSTANCE SubWithP WITH P <- q IN <<M(10)!SubOpP, M(10)!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_let_cap = "\
---- MODULE MainLetCap ----
EXTENDS Naturals, Sequences
VARIABLE x
Val(k) == LET M == INSTANCE SubWithP WITH P <- k IN <<M!SubOpP, M!SubUse>>
Init == x = Val(10)
Next == x' = x
====
";
    let main_let_named_sub = "\
---- MODULE MainLetNamedSub ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE MidWithNamedSub IN <<M!MidSDir, M!S!SubOpP, M!S!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_init_pair = "\
---- MODULE MainInitPair ----
EXTENDS Naturals, Sequences
VARIABLE x
Init == LET M == INSTANCE SubWithP WITH P <- 10 IN x = <<M!SubOpP, M!SubUse>>
Next == x' = x
====
";
    let sub_live = "\
---- MODULE SubLive ----
EXTENDS Naturals
CONSTANT P
VARIABLE v
SubOpP == P + 1
SubProp == []<>(v = 11)
====
";
    let main_live_1lvl = "\
---- MODULE MainLive1Lvl ----
EXTENDS Naturals
VARIABLE x
Init == x = 11
Next == x' = x
PropSub == LET M == INSTANCE SubLive WITH P <- 10, v <- x IN M!SubProp
====
";

    let sp_let_s = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidWithS", mid_with_s),
            ("MainLetS", main_let_s),
        ],
        "MainLetS",
        &[],
    )
    .expect("MainLetS must compile");
    // Parameterized sub-instance S(q) inside LET must NOT emit an outer `$let_inst0!M!S!SubOpP` wrapper.
    assert!(sp_let_s.find_op("$let_inst0!M!S!SubOpP").is_none());
    let s_impl = sp_let_s
        .find_op("$let_inst0!M!S!$impl!SubOpP")
        .expect("$let_inst0!M!S!$impl!SubOpP");
    assert!(!s_impl.is_inst_wrapper && s_impl.inst_isolated && !s_impl.overridable);
    assert_eq!(s_impl.inst_extra_params, 1);
    assert!(sp_let_s.find_op("$let_inst0!M!MidSDir").is_some());

    let sp_let_param = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainLetParam", main_let_param)],
        "MainLetParam",
        &[],
    )
    .expect("MainLetParam must compile");
    assert!(sp_let_param.find_op("$let_inst0!M!SubOpP").is_none());
    let param_impl = sp_let_param
        .find_op("$let_inst0!M!$impl!SubOpP")
        .expect("$let_inst0!M!$impl!SubOpP");
    assert!(!param_impl.is_inst_wrapper && param_impl.inst_isolated && !param_impl.overridable);
    assert_eq!(param_impl.inst_extra_params, 1);

    let sp_let_cap = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainLetCap", main_let_cap)],
        "MainLetCap",
        &[],
    )
    .expect("MainLetCap must compile");
    // Outer captured `k` on 0-ary `M == INSTANCE SubWithP WITH P <- k` MUST keep its LET wrapper.
    let cap_wrap = sp_let_cap
        .find_op("$let_inst0!M!SubOpP")
        .expect("$let_inst0!M!SubOpP");
    assert!(cap_wrap.is_inst_wrapper && cap_wrap.inst_isolated);
    assert_eq!(cap_wrap.inst_extra_params, 1);

    let sp_let_named = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidWithNamedSub", mid_with_named_sub),
            ("MainLetNamedSub", main_let_named_sub),
        ],
        "MainLetNamedSub",
        &[],
    )
    .expect("MainLetNamedSub must compile");
    let named_wrap = sp_let_named
        .find_op("$let_inst0!M!S!SubOpP")
        .expect("$let_inst0!M!S!SubOpP");
    assert!(named_wrap.is_inst_wrapper && named_wrap.inst_isolated);
    assert_eq!(named_wrap.inst_extra_params, 0);

    let sp_init_pair = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainInitPair", main_init_pair)],
        "MainInitPair",
        &[],
    )
    .expect("MainInitPair must compile");
    let init_op = sp_init_pair.find_op("Init").expect("Init");
    assert_eq!(init_op.level, eistla_ir::OpLevel::State);
    assert!(matches!(
        init_op.body,
        eistla_ir::OpBody::Expr(eistla_ir::HirExpr::Let { .. })
    ));

    let sp_live = compile_from_map(
        &[("SubLive", sub_live), ("MainLive1Lvl", main_live_1lvl)],
        "MainLive1Lvl",
        &[],
    )
    .expect("MainLive1Lvl must compile");
    let prop_op = sp_live.find_op("PropSub").expect("PropSub");
    assert_eq!(prop_op.level, eistla_ir::OpLevel::Temporal);
    let sub_prop_wrap = sp_live
        .find_op("$let_inst0!M!SubProp")
        .expect("$let_inst0!M!SubProp");
    assert_eq!(sub_prop_wrap.level, eistla_ir::OpLevel::Temporal);
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_iter7_outer_non_const_let_inst_seqs_and_param_mid1_unnamed_wrappers() {
    let base_def = "\
---- MODULE BaseDef ----
A == 1
====
";
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Naturals
CONSTANT P
SubOpP == P + 1
SubUse == SubOpP + 100
====
";
    let mid1 = "\
---- MODULE Mid1 ----
EXTENDS Naturals
INSTANCE SubWithP WITH P <- 10
MidDirect == SubOpP
MidIndirect == SubUse
====
";
    let mid_loc = "\
---- MODULE MidLoc ----
EXTENDS Naturals
LOCAL INSTANCE SubWithP WITH P <- 10
MidLocDirect == SubOpP
====
";
    let mid_with_s_mid1 = "\
---- MODULE MidWithSMid1 ----
EXTENDS Naturals
S(q) == INSTANCE Mid1
MidSDir == S(1)!SubOpP
====
";
    let main_cav1 = "\
---- MODULE MainCav1 ----
EXTENDS Naturals
VARIABLE x
Init == LET M == INSTANCE SubWithP WITH P <- 10
        IN x = (LET y == M!SubOpP IN y)
Next == x' = x
====
";
    let main_cav_nested = "\
---- MODULE MainCavNested ----
EXTENDS Naturals
VARIABLE x
Init == LET M == INSTANCE SubWithP WITH P <- 10
        IN x = (LET N == INSTANCE SubWithP WITH P <- M!SubOpP IN N!SubOpP)
Next == x' = x
====
";
    let main_ctrl = "\
---- MODULE MainCtrl ----
EXTENDS Naturals, Sequences
VARIABLE x
Init == LET M == INSTANCE BaseDef
        IN x = <<M!A, (LET N == INSTANCE SubWithP WITH P <- 10 IN N!SubOpP)>>
Next == x' = x
====
";
    let main_param_mid1 = "\
---- MODULE MainParamMid1 ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M(q) == INSTANCE Mid1 IN <<M(1)!MidDirect, M(1)!SubOpP, M(1)!SubUse>>
Init == x = Val
Next == x' = x
====
";
    let main_let_s_mid1 = "\
---- MODULE MainLetSMid1 ----
EXTENDS Naturals, Sequences
VARIABLE x
Val == LET M == INSTANCE MidWithSMid1 IN <<M!MidSDir, M!S(1)!MidDirect, M!S(1)!SubOpP>>
Init == x = Val
Next == x' = x
====
";
    let main_nonlet_param_mid1 = "\
---- MODULE MainNonLetParamMid1 ----
EXTENDS Naturals, Sequences
VARIABLE x
N(q) == INSTANCE Mid1
Init == x = <<N(1)!MidDirect, N(1)!SubOpP, N(1)!SubUse>>
Next == x' = x
====
";
    let main_param_mid_loc = "\
---- MODULE MainParamMidLoc ----
EXTENDS Naturals
VARIABLE x
N(q) == INSTANCE MidLoc
Init == x = N(1)!MidLocDirect
Next == x' = x
====
";

    let sp_cav1 = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainCav1", main_cav1)],
        "MainCav1",
        &[],
    )
    .expect("MainCav1 must compile");
    let eistla_ir::OpBody::Expr(eistla_ir::HirExpr::Let {
        body: cav1_body,
        inst_seqs: cav1_seqs,
        ..
    }) = &sp_cav1.find_op("Init").expect("Init").body
    else {
        panic!("expected outer HirExpr::Let");
    };
    assert_eq!(cav1_seqs, &[0]);
    let eistla_ir::HirExpr::BinOp { rhs: cav1_rhs, .. } = cav1_body.as_ref() else {
        panic!("expected BinOp");
    };
    let eistla_ir::HirExpr::Let {
        inst_seqs: cav1_inner_seqs,
        ..
    } = cav1_rhs.as_ref()
    else {
        panic!("expected inner HirExpr::Let");
    };
    assert_eq!(cav1_inner_seqs.as_slice(), []);

    let sp_nested = compile_from_map(
        &[("SubWithP", sub_with_p), ("MainCavNested", main_cav_nested)],
        "MainCavNested",
        &[],
    )
    .expect("MainCavNested must compile");
    let eistla_ir::OpBody::Expr(eistla_ir::HirExpr::Let {
        body: nested_body,
        inst_seqs: nested_outer_seqs,
        ..
    }) = &sp_nested.find_op("Init").expect("Init").body
    else {
        panic!("expected outer HirExpr::Let");
    };
    assert_eq!(nested_outer_seqs, &[0]);
    let eistla_ir::HirExpr::BinOp {
        rhs: nested_rhs, ..
    } = nested_body.as_ref()
    else {
        panic!("expected BinOp");
    };
    let eistla_ir::HirExpr::Let {
        inst_seqs: nested_inner_seqs,
        ..
    } = nested_rhs.as_ref()
    else {
        panic!("expected inner HirExpr::Let");
    };
    assert_eq!(nested_inner_seqs, &[1]);

    let sp_ctrl = compile_from_map(
        &[
            ("BaseDef", base_def),
            ("SubWithP", sub_with_p),
            ("MainCtrl", main_ctrl),
        ],
        "MainCtrl",
        &[],
    )
    .expect("MainCtrl must compile");
    let eistla_ir::OpBody::Expr(eistla_ir::HirExpr::Let {
        body: ctrl_body,
        inst_seqs: ctrl_outer_seqs,
        ..
    }) = &sp_ctrl.find_op("Init").expect("Init").body
    else {
        panic!("expected outer HirExpr::Let");
    };
    assert_eq!(ctrl_outer_seqs, &[0]);
    let eistla_ir::HirExpr::BinOp { rhs: ctrl_rhs, .. } = ctrl_body.as_ref() else {
        panic!("expected BinOp");
    };
    let eistla_ir::HirExpr::Tuple(ctrl_elems, _) = ctrl_rhs.as_ref() else {
        panic!("expected Tuple");
    };
    let eistla_ir::HirExpr::Let {
        inst_seqs: ctrl_inner_seqs,
        ..
    } = &ctrl_elems[1]
    else {
        panic!("expected inner HirExpr::Let");
    };
    assert_eq!(ctrl_inner_seqs, &[1]);

    let sp_param_mid1 = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("Mid1", mid1),
            ("MainParamMid1", main_param_mid1),
        ],
        "MainParamMid1",
        &[],
    )
    .expect("MainParamMid1 must compile");
    assert!(sp_param_mid1.find_op("$let_inst0!M!SubOpP").is_none());
    let mid1_idx = sp_param_mid1
        .module_names
        .iter()
        .position(|m| m == "Mid1")
        .expect("Mid1");
    let sub_idx = sp_param_mid1
        .module_names
        .iter()
        .position(|m| m == "SubWithP")
        .expect("SubWithP");
    let param_mid1_wrap = sp_param_mid1
        .find_op("$let_inst0!M!$impl!SubOpP")
        .expect("$let_inst0!M!$impl!SubOpP");
    assert_eq!(usize::from(param_mid1_wrap.module.0), mid1_idx);
    assert!(param_mid1_wrap.is_inst_wrapper);
    assert!(!param_mid1_wrap.inst_isolated);
    assert!(!param_mid1_wrap.overridable);
    assert_eq!(param_mid1_wrap.inst_extra_params, 1);
    let param_sub_impl = sp_param_mid1
        .ops
        .iter()
        .find(|o| o.name.starts_with("$let_inst0!M!$inst") && o.name.ends_with("!$impl!SubOpP"))
        .expect("inner SubWithP impl");
    assert_eq!(usize::from(param_sub_impl.module.0), sub_idx);
    assert!(!param_sub_impl.is_inst_wrapper);
    assert!(param_sub_impl.inst_isolated);
    assert_eq!(param_sub_impl.inst_extra_params, 1);

    let sp_let_s_mid1 = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("Mid1", mid1),
            ("MidWithSMid1", mid_with_s_mid1),
            ("MainLetSMid1", main_let_s_mid1),
        ],
        "MainLetSMid1",
        &[],
    )
    .expect("MainLetSMid1 must compile");
    let s_mid1_idx = sp_let_s_mid1
        .module_names
        .iter()
        .position(|m| m == "Mid1")
        .expect("Mid1");
    let s_mid1_wrap = sp_let_s_mid1
        .find_op("$let_inst0!M!S!$impl!SubOpP")
        .expect("$let_inst0!M!S!$impl!SubOpP");
    assert_eq!(usize::from(s_mid1_wrap.module.0), s_mid1_idx);
    assert!(s_mid1_wrap.is_inst_wrapper);
    assert_eq!(s_mid1_wrap.inst_extra_params, 1);

    let sp_nonlet_mid1 = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("Mid1", mid1),
            ("MainNonLetParamMid1", main_nonlet_param_mid1),
        ],
        "MainNonLetParamMid1",
        &[],
    )
    .expect("MainNonLetParamMid1 must compile");
    let nonlet_mid1_idx = sp_nonlet_mid1
        .module_names
        .iter()
        .position(|m| m == "Mid1")
        .expect("Mid1");
    let n_wrap = sp_nonlet_mid1.find_op("N!SubOpP").expect("N!SubOpP");
    let n_impl = sp_nonlet_mid1
        .find_op("N!$impl!SubOpP")
        .expect("N!$impl!SubOpP");
    assert_eq!(usize::from(n_wrap.module.0), nonlet_mid1_idx);
    assert_eq!(usize::from(n_impl.module.0), nonlet_mid1_idx);
    assert!(n_wrap.is_inst_wrapper && n_impl.is_inst_wrapper);
    assert_eq!(n_wrap.inst_extra_params, 1);
    assert_eq!(n_impl.inst_extra_params, 1);

    let sp_param_midloc = compile_from_map(
        &[
            ("SubWithP", sub_with_p),
            ("MidLoc", mid_loc),
            ("MainParamMidLoc", main_param_mid_loc),
        ],
        "MainParamMidLoc",
        &[],
    )
    .expect("MainParamMidLoc must compile");
    let midloc_idx = sp_param_midloc
        .module_names
        .iter()
        .position(|m| m == "MidLoc")
        .expect("MidLoc");
    let n_loc_wrap = sp_param_midloc
        .find_op("N!LOCAL!SubOpP")
        .expect("N!LOCAL!SubOpP");
    assert_eq!(usize::from(n_loc_wrap.module.0), midloc_idx);
    assert!(n_loc_wrap.is_inst_wrapper);
    assert!(n_loc_wrap.inst_isolated);
    assert!(!n_loc_wrap.overridable);
    assert_eq!(n_loc_wrap.inst_extra_params, 1);
}

#[test]
fn tier1_iter8_is_plain_literal_and_captured_extra_params() {
    let sub_with_p = r#"---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubInt == 77
SubParen == (77)
SubDoubleParen == ((77))
SubStr == "hi"
SubParenStr == ("hi")
SubNeg == -77
SubParenNeg == (-77)
SubBool == TRUE
SubOpP == P + 1
SubId(y) == y + P
====
"#;
    let main_tla = r"---- MODULE Main ----
EXTENDS Integers
VARIABLE x
Use(y) == LET M == INSTANCE SubWithP WITH P <- 10 IN y = M!SubOpP
Init == x = 0
Next == UNCHANGED x
Inv == Use(x)
====
";
    let spec = compile_from_map(&[("SubWithP", sub_with_p), ("Main", main_tla)], "Main", &[])
        .expect("Main must compile");

    let impl_int = spec.find_op("$let_inst0!M!$impl!SubInt").expect("SubInt");
    let impl_paren_int = spec
        .find_op("$let_inst0!M!$impl!SubParen")
        .expect("SubParen");
    let impl_double_paren_int = spec
        .find_op("$let_inst0!M!$impl!SubDoubleParen")
        .expect("SubDoubleParen");
    let impl_str = spec.find_op("$let_inst0!M!$impl!SubStr").expect("SubStr");
    let impl_wrapped_str = spec
        .find_op("$let_inst0!M!$impl!SubParenStr")
        .expect("SubParenStr");
    let impl_neg = spec.find_op("$let_inst0!M!$impl!SubNeg").expect("SubNeg");
    let impl_wrapped_neg = spec
        .find_op("$let_inst0!M!$impl!SubParenNeg")
        .expect("SubParenNeg");
    let impl_bool = spec.find_op("$let_inst0!M!$impl!SubBool").expect("SubBool");
    let impl_opp = spec.find_op("$let_inst0!M!$impl!SubOpP").expect("SubOpP");
    let impl_id = spec.find_op("$let_inst0!M!$impl!SubId").expect("SubId");
    let wrap_opp = spec.find_op("$let_inst0!M!SubOpP").expect("M!SubOpP");
    let wrap_id = spec.find_op("$let_inst0!M!SubId").expect("M!SubId");

    assert!(impl_int.is_plain_literal);
    assert!(impl_paren_int.is_plain_literal);
    assert!(impl_double_paren_int.is_plain_literal);
    assert!(impl_str.is_plain_literal);
    assert!(impl_wrapped_str.is_plain_literal);
    assert!(!impl_neg.is_plain_literal);
    assert!(!impl_wrapped_neg.is_plain_literal);
    assert!(!impl_bool.is_plain_literal);
    assert!(!impl_opp.is_plain_literal);
    assert!(!impl_id.is_plain_literal);

    assert_eq!(wrap_opp.inst_extra_params, 1);
    assert_eq!(wrap_opp.params.len(), 1);
    assert_eq!(wrap_id.inst_extra_params, 1);
    assert_eq!(wrap_id.params.len(), 2);
}

#[test]
fn tier1_iter10_boxev_evbox_let_with_primed_instance_and_level_controls() {
    let sub_with_p = r"---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";
    let sub_with_var = r"---- MODULE SubWithVar ----
EXTENDS Integers
VARIABLE P
SubOpP == P + 1
====
";

    for (tag, prop) in [
        (
            "BoxEvLetWithPrime",
            "[]<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvBoxLetWithPrime",
            "<>[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotBoxEvLetWithPrime",
            "~[]<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxEvNestedLetWithPrime",
            "[]<>(LET a == 1 IN LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        ("BoxEvLetLocalPrime", "[]<>(LET a == x' IN a = 100)"),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .unwrap_or_else(|e| panic!("{tag} must compile: {e:?}"));
    }

    for (tag, prop) in [
        ("BareBoxEvPrime", "[]<>(x' = 100)"),
        ("BareEvBoxPrime", "<>[](x' = 100)"),
        (
            "BoxLetWithPrimeNoEv",
            "[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvLetWithPrimeNoBox",
            "<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxEvNotLetWithPrime",
            "[]<>(~(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP # 100))",
        ),
        (
            "LetOutsideBoxEvPrime",
            "LET M == INSTANCE SubWithP WITH P <- x' IN []<>(M!SubOpP = 100)",
        ),
        (
            "BoxEvSubWithVarPrime",
            "[]<>(LET M == INSTANCE SubWithVar WITH P <- x' IN M!SubOpP = 100)",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        let err = compile_from_map(
            &[
                ("SubWithP", sub_with_p),
                ("SubWithVar", sub_with_var),
                (tag, &main_tla),
            ],
            tag,
            &[],
        )
        .expect_err(&format!("{tag} must fail level checking"));
        assert!(
            err.message.contains("exceeds the maximum level allowed")
                || err
                    .message
                    .contains("VARIABLE parameter must be at most State level"),
            "unexpected error for {tag}: {}",
            err.message
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_iter11_not_duality_let_with_primed_instance_and_controls() {
    let sub_with_p = r"---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";
    let sub_with_var = r"---- MODULE SubWithVar ----
EXTENDS Integers
VARIABLE P
SubOpP == P + 1
====
";

    for (tag, prop) in [
        (
            "BoxNotBoxLetWithPrime",
            "[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvNotEvLetWithPrime",
            "<>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxNot3BoxLetWithPrime",
            "[]~~~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvNot3EvLetWithPrime",
            "<>~~~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "Not2BoxNotBoxLetWithPrime",
            "~~[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxNotBoxNestedLetWithPrime",
            "[]~[](LET a == 1 IN LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "AlwaysBoxNotBoxLetWithPrime",
            "[]([]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "AndBoxNotBoxLetWithPrime",
            "TRUE /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotEvBoxLetWithPrime",
            "~<>[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .unwrap_or_else(|e| panic!("{tag} must compile: {e:?}"));
    }

    for (tag, prop) in [
        (
            "BoxNot2EvLetWithPrime",
            "[]~~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvNot2BoxLetWithPrime",
            "<>~~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxNotEvLetWithPrime",
            "[]~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvNotBoxLetWithPrime",
            "<>~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotBoxNotBoxLetWithPrime",
            "~[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotEvNotEvLetWithPrime",
            "~<>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "Not3BoxNotBoxLetWithPrime",
            "~~~[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "AndNotBoxNotBoxLetWithPrime",
            "TRUE /\\ ~[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxNotBoxNotLetWithPrime",
            "[]~[]~(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxNotBoxInnerBoxLetWithPrime",
            "[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN [](M!SubOpP = 100))",
        ),
        (
            "BoxNotBoxSubWithVarPrime",
            "[]~[](LET M == INSTANCE SubWithVar WITH P <- x' IN M!SubOpP = 100)",
        ),
        ("BareBoxNotBoxPrime", "[]~[](x' = 100)"),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        let err = compile_from_map(
            &[
                ("SubWithP", sub_with_p),
                ("SubWithVar", sub_with_var),
                (tag, &main_tla),
            ],
            tag,
            &[],
        )
        .expect_err(&format!("{tag} must fail level checking"));
        assert!(
            err.message.contains("exceeds the maximum level allowed")
                || err
                    .message
                    .contains("VARIABLE parameter must be at most State level"),
            "unexpected error for {tag}: {}",
            err.message
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_iter12_modal_polarity_and_idempotent_let_primed_instance() {
    let sub_with_p = r"---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";

    for (tag, prop) in [
        (
            "BoxEvEvLetWithPrime",
            "[]<>(<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "EvBoxBoxLetWithPrime",
            "<>([]([](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)))",
        ),
        (
            "EvBoxBoxActualLetWithPrime",
            "<>[]([](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "BoxEvEvEvLetWithPrime",
            "[]<>(<>(<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)))",
        ),
        (
            "BoxBoxNotBoxLetWithPrime",
            "[][]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "EvEvNotEvLetWithPrime",
            "<><>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "Not2BoxBoxNotBoxLetWithPrime",
            "~~[][]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "AndEvNotEvLetWithPrime",
            "TRUE /\\ <>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotBoxBoxEvLetWithPrime",
            "~[][]<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotEvEvBoxLetWithPrime",
            "~<><>[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "LetBoxNotBoxLetWithPrime",
            "LET a == 1 IN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotImpliesLhsBoxNotBoxWithPrime",
            "~(([]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)) => TRUE)",
        ),
        (
            "ImpliesRhsBoxNotBoxWithPrime",
            "TRUE => []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxEvLetChainBoxEvWithPrime",
            "[]<>(LET a == 1 IN <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "BoxLetChainEvWithPrime",
            "[](LET a == 1 IN <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .unwrap_or_else(|e| panic!("{tag} must compile: {e:?}"));
    }

    for (tag, prop) in [
        (
            "NotBoxBoxNotBoxLetWithPrime",
            "~[][]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotEvEvNotEvLetWithPrime",
            "~<><>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "Not3BoxBoxNotBoxLetWithPrime",
            "~~~[][]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotLetBoxNotBoxLetWithPrime",
            "~(LET a == 1 IN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "NotAndBoxNotBoxLetWithPrime",
            "~(TRUE /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "NotExistsBoxNotBoxLetWithPrime",
            "~(\\E k \\in {1} : []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "NotIfBoxNotBoxLetWithPrime",
            "~(IF TRUE THEN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE TRUE)",
        ),
        (
            "NotCaseBoxNotBoxLetWithPrime",
            "~(CASE TRUE -> []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) [] OTHER -> TRUE)",
        ),
        (
            "EvBoxNotBoxLetWithPrime",
            "<>[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxEvNotEvLetWithPrime",
            "[]<>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotEvBoxNotBoxLetWithPrime",
            "~<>[]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotBoxEvNotEvLetWithPrime",
            "~[]<>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "BoxEvBoxEvLetWithPrime",
            "[]<>[]<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)",
        ),
        (
            "NotImpliesRhsBoxNotBoxWithPrime",
            "~(TRUE => []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "ImpliesLhsBoxNotBoxWithPrime",
            "([]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)) => (x = 0)",
        ),
        (
            "BoxEvLetInnerEvBodyWithPrime",
            "[]<>(LET M == INSTANCE SubWithP WITH P <- x' IN <>(M!SubOpP = 100))",
        ),
        (
            "BoxNotBoxInnerEvLetWithPrime",
            "[]~[](<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "EvNotEvInnerBoxLetWithPrime",
            "<>~<>([](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\nProp == {prop}\n===="
        );
        let err = compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .expect_err(&format!("{tag} must fail level checking"));
        assert!(
            err.message.contains("exceeds the maximum level allowed"),
            "unexpected error for {tag}: {}",
            err.message
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_iter13_finding2_pending_transparent_and_d2_opcall_local_polarity() {
    let sub_with_p = r"---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";

    for (tag, prop) in [
        (
            "E3BoxTrueAndBoxNotBox",
            "[](TRUE /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3dEvTrueAndEvNotEv",
            "<>(TRUE /\\ <>~<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3OrBoxFalseOrBoxNotBox",
            "[](FALSE \\/ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3ImpBoxTrueImpBoxNotBox",
            "[](TRUE => []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3BoxEv",
            "[](TRUE /\\ []<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3Ev",
            "[](TRUE /\\ <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3Box",
            "<>(TRUE /\\ [](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "E3NotBoxEv",
            "~[](TRUE /\\ <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "BoxForall1Ev",
            "[]((\\A k \\in {1} : <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)))",
        ),
        (
            "D1NestedLetInNot",
            "[]<>(LET a == 1 IN ~(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "D1ActionCase",
            "[]<>(LET M == INSTANCE SubWithP WITH P <- x' IN CASE x = 99 -> M!SubOpP = 100 [] OTHER -> TRUE)",
        ),
        ("D2PosWrap", "Wrap(TRUE)"),
        ("D2PosTrueAndFoo", "TRUE /\\ Foo"),
        ("D2PosBoxFoo", "[](Foo)"),
        ("D2PosBoxTrueAndFoo", "[](TRUE /\\ Foo)"),
        ("D2PosNotWrapConst99", "~(WrapConst(TRUE))"),
        (
            "D2PosLetDefAnd",
            "LET f == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) IN (TRUE /\\ f)",
        ),
        (
            "D2PosLocalCall",
            "LET F(b) == b /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) IN F(TRUE)",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\n\
             Foo == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)\n\
             Wrap(b) == b /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)\n\
             WrapConst(b) == b /\\ []~[](LET M == INSTANCE SubWithP WITH P <- 10 IN (x = 99 /\\ M!SubOpP = 99))\n\
             Prop == {prop}\n===="
        );
        compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .unwrap_or_else(|e| panic!("{tag} must compile: {e:?}"));
    }

    for (tag, prop) in [
        (
            "CtrlBoxTrueAndEvBox",
            "[](TRUE /\\ <>[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "CtrlEvTrueAndBoxEv",
            "<>(TRUE /\\ []<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "CtrlNotBoxTrueAndBoxNotBox",
            "~[](TRUE /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100))",
        ),
        (
            "CtrlBoxNotTrueAndBoxNotBox",
            "[](~(TRUE /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)))",
        ),
        (
            "CtrlBoxNotTrueAndEv",
            "[](~(TRUE /\\ <>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)))",
        ),
        (
            "CtrlBoxEvImpliesState",
            "[]((<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)) => (x = 99))",
        ),
        (
            "CtrlBoxBnbImpliesState",
            "[](([]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)) => (x = 99))",
        ),
        ("D2NotWrapPrime", "~(Wrap(TRUE))"),
        ("D2NotAndFooPrime", "~(TRUE /\\ Foo)"),
        ("D2NotFooPrime", "~Foo"),
        ("D2ImpliesLhsFooPrime", "Foo => FALSE"),
        ("D2ImpliesLhsWrapPrime", "Wrap(TRUE) => FALSE"),
        (
            "D2NotLocalCallPrime",
            "~(LET F(b) == b /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) IN F(TRUE))",
        ),
        (
            "D2NotLetDefAndPrime",
            "~(LET f == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) IN (TRUE /\\ f))",
        ),
        (
            "D2NotLetDefDirectPrime",
            "~(LET f == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) IN f)",
        ),
        (
            "D2UnusedSiblingLetDefNegated",
            "LET f == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) g == ~f IN TRUE",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\n\
             Foo == []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)\n\
             Wrap(b) == b /\\ []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100)\n\
             Prop == {prop}\n===="
        );
        let err = compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .expect_err(&format!("{tag} must fail level checking"));
        assert!(
            err.message.contains("exceeds the maximum level allowed"),
            "unexpected error for {tag}: {}",
            err.message
        );
    }

    for (tag, src_body) in [
        (
            "RecBoxNotBoxPrime",
            "RECURSIVE R(_)\nR(n) == IF n = 0 THEN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE R(n - 1)\nProp == R(1)",
        ),
        (
            "RecBoxEvPrime",
            "RECURSIVE R(_)\nR(n) == IF n = 0 THEN []<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE R(n - 1)\nProp == R(1)",
        ),
        (
            "RecElseBoxNotBoxPrime",
            "RECURSIVE R(_)\nR(n) == IF n = 0 THEN TRUE ELSE ([]~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) /\\ R(n - 1))\nProp == R(1)",
        ),
        (
            "MutRecBoxNotBoxPrime",
            "RECURSIVE A(_), B(_)\nA(n) == IF n = 0 THEN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE B(n - 1)\nB(n) == A(n)\nProp == A(1)",
        ),
        (
            "RecModalNeg",
            "RECURSIVE R(_)\nR(n) == IF n = 0 THEN []~[](LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE R(n - 1)\nProp == ~R(1)",
        ),
        (
            "LetRecBoxEvPrime",
            "Prop == LET RECURSIVE L(_) L(n) == IF n = 0 THEN []<>(LET M == INSTANCE SubWithP WITH P <- x' IN M!SubOpP = 100) ELSE L(n - 1) IN L(1)",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\n{src_body}\n===="
        );
        let err = compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[])
            .expect_err(&format!(
                "{tag} recursive temporal operator must fail level checking"
            ));
        assert!(
            err.message.contains("exceeds the maximum level allowed"),
            "unexpected recursive level error for {tag}: {}",
            err.message
        );
    }

    for (tag, src_body) in [
        (
            "RecConstPositive",
            "RECURSIVE R(_)\nR(n) == IF n <= 0 THEN 0 ELSE R(n - 1)\nProp == [](R(2) = 0)",
        ),
        (
            "RecStatePositive",
            "RECURSIVE S(_)\nS(n) == IF n <= 0 THEN x = 99 ELSE S(n - 1)\nProp == [](S(2))",
        ),
        (
            "RecActionPositiveInNext",
            "RECURSIVE A(_)\nA(n) == IF n <= 0 THEN x' = x ELSE A(n - 1)\nNextRec == A(1)\nProp == [](x = 99)",
        ),
    ] {
        let main_tla = format!(
            "---- MODULE {tag} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 99\nNext == UNCHANGED x\n{src_body}\n===="
        );
        compile_from_map(&[("SubWithP", sub_with_p), (tag, &main_tla)], tag, &[]).unwrap_or_else(
            |e| panic!("{tag} non-temporal RECURSIVE operator must compile: {e:?}"),
        );
    }
}

#[test]
fn tier1_iter15_temporal_and_or_preserves_nontemporal_subgroups() {
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";
    let main_tla = "\
---- MODULE Main ----
EXTENDS Integers
VARIABLE x
Init == x = 99
Next == UNCHANGED x
NestedInfix == []((TRUE /\\ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99)) /\\ <>(x = 99))
BulletFlat == [](
    /\\ TRUE
    /\\ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99)
    /\\ <>(x = 99))
====
";
    let spec = compile_from_map(&[("SubWithP", sub_with_p), ("Main", main_tla)], "Main", &[])
        .expect("compile Main");
    let OpBody::Expr(HirExpr::Always(nested_inner, _)) = &spec.find_op("NestedInfix").unwrap().body
    else {
        panic!("expected Always");
    };
    assert!(
        matches!(nested_inner.as_ref(), HirExpr::And(items, _) if items.len() == 2 && matches!(items[0], HirExpr::And(..))),
        "NestedInfix must keep non-temporal (TRUE /\\ LET ...) unflattened: {nested_inner:?}"
    );
    let OpBody::Expr(HirExpr::Always(bullet_inner, _)) = &spec.find_op("BulletFlat").unwrap().body
    else {
        panic!("expected Always");
    };
    assert!(
        matches!(bullet_inner.as_ref(), HirExpr::And(items, _) if items.len() == 3 && matches!(items[1], HirExpr::Let { .. })),
        "BulletFlat must keep 3 direct conjuncts with LET M at top level: {bullet_inner:?}"
    );
}

#[test]
fn tier1_iter16_wb2_local_temporal_grouping_and_wb3_unused_temporal_capture() {
    let sub_with_p = "\
---- MODULE SubWithP ----
EXTENDS Integers
CONSTANT P
SubOpP == P + 1
====
";
    let main_tla = "\
---- MODULE Main ----
EXTENDS Integers
VARIABLE x
Init == x = 99
Next == UNCHANGED x
LocalCallAnd == [](LET F(z) == <>(x = z) IN ((TRUE /\\ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99)) /\\ F(99)))
BulletLocalCallAnd == [](LET F(z) == <>(x = z) IN
    /\\ (TRUE /\\ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99))
    /\\ F(99))
LocalCallOr == [](LET F(z) == <>(x = z) IN ((FALSE \\/ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99)) /\\ F(99)))
LocalVarAnd == [](LET f == <>(x = 99) IN ((TRUE /\\ (LET M == INSTANCE SubWithP WITH P <- 10 IN M!SubOpP = 99)) /\\ f))
Challenge1 == LET T == <>(x = 99) IN LET M == INSTANCE SubWithP WITH P <- 10 IN [](M!SubOpP = 11 /\\ T)
====
";
    let spec = compile_from_map(&[("SubWithP", sub_with_p), ("Main", main_tla)], "Main", &[])
        .expect("compile Main");

    for op_name in [
        "LocalCallAnd",
        "BulletLocalCallAnd",
        "LocalCallOr",
        "LocalVarAnd",
    ] {
        let OpBody::Expr(HirExpr::Always(inner, _)) = &spec.find_op(op_name).unwrap().body else {
            panic!("{op_name}: expected Always");
        };
        let HirExpr::Let { body, .. } = inner.as_ref() else {
            panic!("{op_name}: expected Let");
        };
        assert!(
            matches!(body.as_ref(), HirExpr::And(items, _) if items.len() == 2 && matches!(items[0], HirExpr::And(..) | HirExpr::Or(..))),
            "{op_name} must preserve non-temporal subgroup unflattened: {body:?}"
        );
    }

    // WB-3: unused outer Temporal LET locals must not be captured as formal parameters
    // of $let_inst*!M!SubOpP.
    let wrap_op = spec
        .ops
        .iter()
        .filter(|o| o.name.ends_with("!M!SubOpP"))
        .collect::<Vec<_>>();
    assert_eq!(wrap_op.len(), 5);
    for op in wrap_op {
        assert_eq!(
            op.inst_extra_params, 0,
            "{} must not capture unused outer Temporal locals: {:?}",
            op.name, op.params
        );
        assert!(
            op.params.is_empty(),
            "{} must have 0 params: {:?}",
            op.name,
            op.params
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier2_proof_and_use_hide_semantic_validation() {
    let sub_ok = "\
---- MODULE SubProofOk ----
EXTENDS Naturals
CONSTANT K
SubOp(a, b) == a + b + K
THEOREM SubSeq == ASSUME NEW u \\in Nat PROVE u = u
  <1>1. u = u
  <1> QED BY <1>1
====
";
    let main_ok = "\
---- MODULE MainProofOk ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
M == INSTANCE SubProofOk WITH K <- 1
H(a, b) == a + b
THEOREM SeqThm == ASSUME NEW n \\in Nat PROVE n = n
  <1>1. n = n
  <1> QED BY <1>1
THEOREM SelfRef == TRUE
  BY SelfRef
THEOREM MainThm == \\A k \\in {1, 2} : \\E m \\in Nat : m = k
  <1> USE DEF Init, +, M!SubOp, H
  <1>1. TAKE k \\in {1, 2}
  <1>2. DEFINE d == k
               rec[i \\in 1..2] == IF i = 1 THEN 1 ELSE rec[i - 1]
               Op(z) == z + d
  <1>3. WITNESS d \\in Nat
  <1>4. SUFFICES ASSUME NEW y \\in Nat PROVE y = y
    <2>1. x' = x
      OBVIOUS
    <2>2. \\A u : u = u
      OBVIOUS
    <2> QED BY <2>1, <2>2, <1>1, SeqThm, SeqThm!1, M!SubSeq, M!SubSeq!1
  <1>5. y = y
  <1>6. PICK w \\in {1} : w = 1
    OBVIOUS
  <1>7. w = 1
  <1>8. ASSUME NEW z \\in Nat PROVE z = z
    <2>1. z = z
    <2> QED BY <2>1
  <1>9. CASE k = 1
    OBVIOUS
  <1>10. HAVE d \\in Nat
  <1> HIDE DEF d, rec, Op
  <1> QED BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF d, rec, Op, H, M!SubOp
USE TRUE
HIDE DEF Init, H
====
";
    compile_from_map(
        &[("SubProofOk", sub_ok), ("MainProofOk", main_ok)],
        "MainProofOk",
        &[],
    )
    .expect("valid proof constructs and scopes must compile");

    let bad_cases = [
        (
            "bad_step_ident",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>a. NoSuchOp\n  OBVIOUS\n<1> QED\n  OBVIOUS\n====",
        ),
        (
            "bad_qed_by_fact",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1> QED BY NoSuchFact\n====",
        ),
        (
            "bad_qed_by_def",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1> QED BY DEF NoSuchDef\n====",
        ),
        (
            "bad_top_use_hide",
            "---- MODULE Bad ----\nUSE NoSuchUse\n====",
        ),
        (
            "bad_top_use_hide_def",
            "---- MODULE Bad ----\nHIDE DEF NoSuchHide\n====",
        ),
        (
            "bad_step_ref_missing",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. TRUE\n<1> QED BY <99>1\n====",
        ),
        (
            "bad_nested_step_ref_leaked",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>a. TRUE\n  <2>1. TRUE\n  <2> QED\n<1> QED BY <2>1\n====",
        ),
        (
            "bad_suffices_new_in_own_subproof",
            "---- MODULE Bad ----\nEXTENDS Naturals\nTHEOREM T == TRUE\n<1>1. SUFFICES ASSUME NEW y \\in Nat PROVE y = y\n  <2>1. y = y\n  <2> QED BY <2>1\n<1> QED\n====",
        ),
        (
            "bad_pick_var_in_own_subproof",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. PICK w \\in {1} : w = 1\n  <2>1. w = 1\n  <2> QED BY <2>1\n<1> QED\n====",
        ),
        (
            "bad_sequent_new_leaked_to_sibling",
            "---- MODULE Bad ----\nEXTENDS Naturals\nTHEOREM T == TRUE\n<1>1. ASSUME NEW z \\in Nat PROVE z = z\n  OBVIOUS\n<1>2. z = z\n<1> QED\n====",
        ),
        (
            "bad_double_prime_in_proof",
            "---- MODULE Bad ----\nVARIABLE x\nTHEOREM T == TRUE\n<1>1. x'' = x\n<1> QED\n====",
        ),
        (
            "bad_self_ref_theorem_stmt",
            "---- MODULE Bad ----\nTHEOREM SelfRef == SelfRef\n====",
        ),
        (
            "bad_hide_op",
            "---- MODULE Bad ----\nOp == 1\nHIDE Op\n====",
        ),
        (
            "bad_hide_op_in_proof",
            "---- MODULE Bad ----\nOp == 1\nTHEOREM T == TRUE\n<1>1. HIDE Op\n<1> QED\n====",
        ),
        (
            "bad_by_thm_selector_oob",
            "---- MODULE Bad ----\nM == INSTANCE Sub\nTHEOREM T == TRUE\nBY M!SubSeqThm!99\n====",
        ),
        (
            "bad_by_runnable_thm_selector_oob",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1> QED BY T!1\n====",
        ),
        (
            "bad_by_step_selector_oob",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. TRUE\n  <2>1. 1 = 1\n  <2> QED\n<1> QED BY <1>1!1\n====",
        ),
        (
            "bad_by_def_param_inst",
            "---- MODULE Bad ----\nM(p) == INSTANCE ParamSub\nTHEOREM T == TRUE\nBY DEF M(1)!SubOp\n====",
        ),
        (
            "bad_by_def_var_or_const_or_bool",
            "---- MODULE Bad ----\nVARIABLE x\nTHEOREM T == TRUE\nBY DEF x\n====",
        ),
        (
            "bad_by_def_const",
            "---- MODULE Bad ----\nCONSTANT C\nTHEOREM T == TRUE\nBY DEF C\n====",
        ),
        (
            "bad_by_def_true",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\nBY DEF TRUE\n====",
        ),
        (
            "bad_hide_define_step",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>a. DEFINE d == 1\n<1>b. HIDE <1>a\n<1> QED\n====",
        ),
        (
            "bad_by_nonzero_arity_fact",
            "---- MODULE Bad ----\nF(a) == a\nTHEOREM T == TRUE\nBY F\n====",
        ),
        (
            "bad_def_qualified_missing",
            "---- MODULE Bad ----\nM == INSTANCE Sub\nTHEOREM T == TRUE\nBY DEF M!NoSuch\n====",
        ),
        (
            "bad_def_postfix_missing",
            "---- MODULE Bad ----\nTHEOREM T == TRUE\nBY DEF ^+\n====",
        ),
    ];

    for (label, src) in bad_cases {
        let sub = "---- MODULE Sub ----\nOp == 1\nTHEOREM SubSeqThm == ASSUME NEW n \\in {1, 2} PROVE n = n\n====\n";
        let param_sub = "---- MODULE ParamSub ----\nCONSTANT p\nSubOp == p\n====\n";
        assert!(
            compile_from_map(
                &[("Sub", sub), ("ParamSub", param_sub), ("Bad", src)],
                "Bad",
                &[]
            )
            .is_err(),
            "case `{label}` must be rejected by sema:\n{src}"
        );
    }

    // Valid Iteration 2 proof patterns: step self/subproof refs, runnable/assume-prove selectors,
    // HIDE on theorems/assumptions/steps, and zero-arg DEF selectors on parameterized instances.
    let iter2_param_sub = "\
---- MODULE Iter2ParamSub ----
EXTENDS Naturals
CONSTANT p
SubOp(a) == a + p
THEOREM SubThm == 1 = 1
THEOREM SubSeqThm == ASSUME NEW n \\in {1, 2} PROVE n = n
====
";
    let iter2_main = "\
---- MODULE Iter2ProofOk ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
M(p) == INSTANCE Iter2ParamSub
AXIOM Ax == 1 = 1
ASSUME Asm == 2 = 2
THEOREM SelfRefLeaf == 1 = 1
  BY SelfRefLeaf
THEOREM SelfAssumeProve == ASSUME NEW n \\in {1, 2} PROVE n = n
  <1>1. 1 = 1 BY SelfAssumeProve!2
  <1> QED
THEOREM NestedAndSelfStep == 1 = 1
  <1>1. 1 = 1
  <1>a. 2 = 2
    <2>1. 3 = 3 BY <1>1, <1>a
    <2> QED
  <1>b. 2 = 2 BY <1>b
  <1>2. 4 = 4 BY SelfRefLeaf!1, M(1)!SubSeqThm!1, M(1)!SubThm DEF M!SubOp
  <1>3. HIDE Ax, Asm, <1>1, M(1)!SubThm
  <1> QED BY <1>a, <1>b
HIDE Ax, Asm, M(1)!SubThm
====
";
    compile_from_map(
        &[
            ("Iter2ParamSub", iter2_param_sub),
            ("Iter2ProofOk", iter2_main),
        ],
        "Iter2ProofOk",
        &[],
    )
    .expect("valid Iteration 2 proof patterns must compile");

    // Proof errors inside an INSTANCEd module must also be rejected.
    let sub_bad_proof = "\
---- MODULE SubBadProof ----
THEOREM T == TRUE
<1>a. NoSuchOpInInstancedProof
  OBVIOUS
<1> QED
====
";
    let main_inst_bad = "\
---- MODULE MainInstBad ----
M == INSTANCE SubBadProof
Init == TRUE
====
";
    assert!(
        compile_from_map(
            &[
                ("SubBadProof", sub_bad_proof),
                ("MainInstBad", main_inst_bad)
            ],
            "MainInstBad",
            &[]
        )
        .is_err(),
        "bad proof in INSTANCEd module must be rejected"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier3_proof_step_ref_in_expressions_sema_validation() {
    let ok_cases = [
        (
            "g2_step_sel_stmt_expr",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>a. 1 = 1\n<2>1. <1>a!1\n<2> QED\n<1> QED\n====",
        ),
        (
            "f_step_conj_stmt",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. 1 = 1\n<1>2. <1>1 /\\ TRUE\n<1> QED\n====",
        ),
        (
            "assume_prev_step_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. 1 = 1\n<1>2. ASSUME <1>1 PROVE TRUE\n<1> QED\n====",
        ),
        (
            "have_sel1_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. HAVE 1 = 1\n<1>2. <1>1!1\n<1> QED\n====",
        ),
        (
            "suffices_ap_sel1_1_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. SUFFICES ASSUME 1 = 1 PROVE 2 = 2\n<1>2. <1>1!1!1\n<1> QED\n====",
        ),
        (
            "pick_sel1_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. PICK y \\in {1} : y = 2\n<1>2. <1>1!1 = {1}\n<1> QED\n====",
        ),
        (
            "assume_new_internal_label_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. ASSUME NEW n \\in {1}, A1 :: n = 1 PROVE n = 1\n<2>1. <1>1!A1\n<2> QED\n<1> QED\n====",
        ),
        (
            "qed_colon_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. 1 = 1\n<1>a. QED\n<2>1. <1>a!:\n<2> QED\n====",
        ),
        (
            "have_colon_ok",
            "---- MODULE Ok ----\nEXTENDS Naturals\nTHEOREM T == 1 = 1\n<1>1. HAVE 1 = 1\n<1>2. <1>1!:\n<1> QED\n====",
        ),
    ];
    for (label, src) in ok_cases {
        compile_from_map(&[("Ok", src)], "Ok", &[])
            .unwrap_or_else(|e| panic!("case `{label}` must compile, got: {e}"));
    }

    let bad_cases = [
        (
            "true_sel1_oob",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>a. TRUE\n<2>1. <1>a!1\n<2> QED\n<1> QED\n====",
        ),
        (
            "define_step_in_expr",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. DEFINE d == 1\n<1>2. <1>1 /\\ TRUE\n<1> QED\n====",
        ),
        (
            "self_step_in_stmt",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. <1>1\n<1> QED\n====",
        ),
        (
            "forward_step_in_stmt",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. <1>2\n<1>2. 1 = 1\n<1> QED\n====",
        ),
        (
            "subproof_step_out_of_scope",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. 1 = 1\n<2>1. 1 = 1\n<2> QED\n<1>2. <2>1\n<1> QED\n====",
        ),
        (
            "assume_own_step_err",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. ASSUME <1>1 PROVE TRUE\n<1> QED\n====",
        ),
        (
            "have_bare_in_expr",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. HAVE 1 = 1\n<1>2. <1>1\n<1> QED\n====",
        ),
        (
            "pick_sel2_body_not_visible",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. PICK y \\in {1} : y = 2\n<1>2. <1>1!2\n<1> QED\n====",
        ),
        (
            "take_group_sel2_oob",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. TAKE a, b \\in {1}\n<1>2. <1>1!2 = {1}\n<1> QED\n====",
        ),
        (
            "assume_new_sel1_in_expr",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. ASSUME NEW n \\in {1} PROVE n = n\n<1>2. <1>1!1\n<1> QED\n====",
        ),
        (
            "assume_new_sel1_1_in_by",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. ASSUME NEW n \\in {1} PROVE n = n\n<1>2. 1 = 1 BY <1>1!1!1\n<1> QED\n====",
        ),
        (
            "assume_new_internal_label_leaked",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. ASSUME NEW n \\in {1}, A1 :: n = 1 PROVE n = 1\n<1>2. <1>1!A1\n<1> QED\n====",
        ),
        (
            "suffices_ap_colon_err",
            "---- MODULE Bad ----\nTHEOREM T == 1 = 1\n<1>1. SUFFICES ASSUME 1 = 1 PROVE 2 = 2\n<1>2. <1>1!:\n<1> QED\n====",
        ),
        (
            "use_step_colon_err",
            "---- MODULE Bad ----\nAXIOM Ax == 1 = 1\nTHEOREM T == 1 = 1\n<1>1. USE Ax\n<1>2. <1>1!:\n<1> QED\n====",
        ),
    ];
    for (label, src) in bad_cases {
        assert!(
            compile_from_map(&[("Bad", src)], "Bad", &[]).is_err(),
            "case `{label}` must be rejected by sema:\n{src}"
        );
    }
}

#[test]
fn theorem_assume_prove_temporal_inside_instance_succeeds() {
    let base = "\
---- MODULE BaseThm ----
VARIABLE x
Init == x = 0
Next == x' = 1
Spec == Init /\\ [][Next]_x
THEOREM ASSUME x \\in {0, 1} PROVE Spec => <>(x = 1)
====";
    let inst = "\
---- MODULE InstThm ----
VARIABLE y
I == INSTANCE BaseThm WITH x <- y
Init == y = 0
Next == y' = 1
====";
    compile_from_map(&[("BaseThm", base), ("InstThm", inst)], "InstThm", &[])
        .expect("ASSUME/PROVE with Temporal PROVE inside INSTANCE must pass level checking");
}

#[test]
fn subexpr_selectors_labels_lambdas_and_dfs_token_interning() {
    let mod_a = "\
---- MODULE SubMod ----
EXTENDS Integers
THEOREM T1 == \\A x \\in {1, 2} : x > 0
S == \\E a \\in {1, 2}, b \\in {1, 2} : (a > 0) /\\ L(a, b) :: a + b > 0
THEOREM AP == ASSUME NEW n \\in {1, 2} PROVE n >= 1
==== ";
    let mod_root = "\
---- MODULE RootMod ----
EXTENDS Integers, SubMod
I == INSTANCE SubMod
Higher(F(_)) == F(5)
UseQuant == T1!(3)
UseBangAt == Higher(T1!@)
UseParamLabel == S!(1, 2)!2!L(10, 20)
UseNestedLet == LET Helper(u) == \\E y \\in {1} : u = y IN Higher(Helper(7)!@)
UseShadowedOp(Op(_, _)) == (LET Prod(a, b) == a * b IN Prod(2, 3)) + Op(4, 5)
CheckTokens == [fill |-> 1, x1 |-> 2]
CheckShadowed == UseShadowedOp( + )
==== ";
    let spec = compile_from_map(&[("SubMod", mod_a), ("RootMod", mod_root)], "RootMod", &[])
        .expect("subexpression selector forms must lower cleanly");
    let fill_id = spec
        .strings
        .iter()
        .position(|s| s == "fill")
        .expect("fill interned");
    let x1_id = spec
        .strings
        .iter()
        .position(|s| s == "x1")
        .expect("x1 interned");
    assert!(
        fill_id < x1_id,
        "DFS discovery token interning preserves source token order"
    );
}

#[test]
fn proof_by_use_hide_temporal_theorem_facts_pass_level_check() {
    let base = "\
---- MODULE ProofTempBase ----
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\\ [][Next]_x
Inv == x = 0
THEOREM Invariance == Spec => []Inv
<1>1. Init => Inv OBVIOUS
<1>2. Inv /\\ [Next]_x => Inv' OBVIOUS
<1>3. QED BY <1>1, <1>2 DEF Spec
THEOREM Safety == Spec => []Inv
<1>1. USE Invariance
<1>2. HIDE DEF Spec
<1>3. QED BY Invariance
====";
    let root = "\
---- MODULE ProofTempRoot ----
VARIABLE y
C == INSTANCE ProofTempBase WITH x <- y
Init == y = 0
Next == y' = y
====";
    compile_from_map(
        &[("ProofTempBase", base), ("ProofTempRoot", root)],
        "ProofTempRoot",
        &[],
    )
    .expect("BY / USE / HIDE referencing temporal theorem must pass level checking");

    let non_temp_thm_temp_proof = "\
---- MODULE BadNonTempProof ----
VARIABLE x
THEOREM Bad == x = 0
<1>1. x' = 0
  BY [](x = 0)
<1>2. [](x = 0)
<1>3. QED
====";
    compile_from_map(
        &[("BadNonTempProof", non_temp_thm_temp_proof)],
        "BadNonTempProof",
        &[],
    )
    .expect("non-temporal theorem with temporal proof formula must succeed matching SANY");

    let non_temp_by_temp_thm = "\
---- MODULE NonTempByTempThm ----
VARIABLE x
Next == x' = x
THEOREM TempThm == [][Next]_x OBVIOUS
THEOREM NonTemp == x = 0 BY TempThm
THEOREM DirectBy == x = 0 BY [][x' = x]_x
THEOREM AssumeProveNonTemp ==
  ASSUME x = 0 PROVE x = 0
<1>1. [][x' = x]_x OBVIOUS
<1>2. QED BY <1>1
====";
    compile_from_map(
        &[("NonTempByTempThm", non_temp_by_temp_thm)],
        "NonTempByTempThm",
        &[],
    )
    .expect(
        "non-temporal theorem citing temporal theorem or proof step must succeed matching SANY",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn proof_temporal_goal_level_checks_match_sany() {
    let valid_cases = [
        (
            "ValidSubproof",
            "\
---- MODULE ValidSubproof ----
VARIABLE x
THEOREM [](x = 0)
<1>1. x = 0
  <2>1. (x = 0)
  <2>2. QED
    <3>1. [](x = 0)
    <3>2. QED
<1>2. QED
====",
        ),
        (
            "NonTempSubstepUnderTemp",
            "\
---- MODULE NonTempSubstepUnderTemp ----
VARIABLE x
THEOREM [](x = 0)
<1>1. x = 0
  <2>1. CASE x = 0
  <2>2. HAVE x = 0
  <2>3. WITNESS x
  <2>4. TAKE y \\in {x}
  <2>5. QED
    <3>1. CASE x = 0
    <3>2. QED
<1>2. QED
====",
        ),
        (
            "SufficesGoalTransitions",
            "\
---- MODULE SufficesGoalTransitions ----
VARIABLE x
THEOREM [](x = 0)
<1>1. SUFFICES x = 0
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
THEOREM x = 0
<1>1. SUFFICES [](x = 0)
<1>2. CASE x = 0
<1>3. QED
====",
        ),
        (
            "PickSubproof",
            "\
---- MODULE PickSubproof ----
VARIABLE x
THEOREM [](x = 0)
<1>1. PICK y \\in {1} : y = 1
  <2>1. CASE x = 0
  <2>2. QED
<1>2. PICK z \\in x : z = 0
<1>3. PICK w : w = x
<1>4. QED
====",
        ),
        (
            "ConstStepsUnderTemp",
            "\
---- MODULE ConstStepsUnderTemp ----
CONSTANT C
VARIABLE x
THEOREM [](x = 0)
<1>1. DEFINE D == 1 = 1
<1>2. TAKE y
<1>3. TAKE z \\in C
<1>4. CASE D
<1>5. CASE z \\in C
<1>6. HAVE z \\in C
<1>7. WITNESS C
<1>8. QED
====",
        ),
        (
            "ActionGoalSteps",
            "\
---- MODULE ActionGoalSteps ----
VARIABLE x
THEOREM x' = 0
<1>1. CASE x = 0
<1>2. HAVE x' = 0
<1>3. WITNESS x'
<1>4. TAKE y \\in {x'}
<1>5. QED
====",
        ),
        (
            "NewConstTempSequent",
            "\
---- MODULE NewConstTempSequent ----
VARIABLE x
THEOREM ASSUME NEW c, NEW CONSTANT d PROVE [](x = 0)
<1>1. CASE c = d
<1>2. QED
====",
        ),
        (
            "ActionSubstepVoteProof",
            "\
---- MODULE ActionSubstepVoteProof ----
VARIABLE x
THEOREM [][x' = x]_x
<1>1. ASSUME x = 0, x' = 0 PROVE x' = x
  <2>1. CASE x' = x
  <2>2. HAVE x = 0
  <2>3. QED
<1>2. QED
====",
        ),
    ];

    for (mod_name, src) in valid_cases {
        compile_from_map(&[(mod_name, src)], mod_name, &[])
            .unwrap_or_else(|e| panic!("valid proof case '{mod_name}' unexpectedly failed: {e:?}"));
    }

    // Instance WITH substituting VARIABLE for CONSTANT must re-check proof level rules post-substitution.
    let inst_base = "\
---- MODULE InstProofBase ----
CONSTANT C
THEOREM [](C = 0)
<1>1. CASE C = 0
<1>2. QED
====";
    let inst_root_const = "\
---- MODULE InstProofRootConst ----
I == INSTANCE InstProofBase WITH C <- 1
====";
    compile_from_map(
        &[
            ("InstProofBase", inst_base),
            ("InstProofRootConst", inst_root_const),
        ],
        "InstProofRootConst",
        &[],
    )
    .expect("INSTANCE WITH substituting CONSTANT for proof-module CONSTANT must pass");

    let inst_nontemp_base = "\
---- MODULE InstNonTempBase ----
CONSTANT C
THEOREM 1 = 1
<1>1. CASE C = 0
<1>2. QED
====";
    let inst_nontemp_root = "\
---- MODULE InstNonTempRoot ----
VARIABLE y
I == INSTANCE InstNonTempBase WITH C <- y
====";
    compile_from_map(
        &[
            ("InstNonTempBase", inst_nontemp_base),
            ("InstNonTempRoot", inst_nontemp_root),
        ],
        "InstNonTempRoot",
        &[],
    )
    .expect("INSTANCE WITH substituting VARIABLE into non-temporal theorem proof must pass");

    let inst_root = "\
---- MODULE InstProofRoot ----
VARIABLE y
I == INSTANCE InstProofBase WITH C <- y
====";
    let err = compile_from_map(
        &[("InstProofBase", inst_base), ("InstProofRoot", inst_root)],
        "InstProofRoot",
        &[],
    )
    .expect_err("InstProofRoot substituting VARIABLE for temporal-proof CONSTANT must fail");
    assert!(
        err.message
            .contains("CONSTANT parameter must be Constant level"),
        "expected CONSTANT parameter level error for InstProofRoot, got {err:?}"
    );

    let r2_base = "\
---- MODULE R2Base ----
CONSTANT C
THEOREM [](1 = 1)
<1>1. CASE C = 0
<1>2. QED
====";
    let r2_root = "\
---- MODULE R2 ----
VARIABLE y
I == INSTANCE R2Base WITH C <- y
====";
    let err = compile_from_map(&[("R2Base", r2_base), ("R2", r2_root)], "R2", &[])
        .expect_err("R2 substituting VARIABLE into CASE of temporal theorem must fail");
    assert!(
        err.message
            .contains("CONSTANT parameter must be Constant level"),
        "expected CONSTANT parameter level error for R2, got {err:?}"
    );

    // D2: Instantiating VARIABLE x <- y into temporal CASE must still report Non-constant CASE.
    let d2_base = "\
---- MODULE D2Base ----
VARIABLE x
THEOREM [](1 = 1)
<1>1. CASE x = 0
<1>2. QED
====";
    let d2_root = "\
---- MODULE D2Root ----
VARIABLE y
I == INSTANCE D2Base WITH x <- y
====";
    let err = compile_from_map(&[("D2Base", d2_base), ("D2Root", d2_root)], "D2Root", &[])
        .expect_err(
            "D2Root substituting VARIABLE into VARIABLE CASE of temporal theorem must fail",
        );
    assert!(
        err.message.contains("Non-constant CASE"),
        "expected Non-constant CASE error for D2Root, got {err:?}"
    );

    // D1/D4/D5: Instantiating VARIABLE x <- y into plain step, SUFFICES subcase, and USE is allowed.
    let d145_base = "\
---- MODULE D145Base ----
VARIABLE x
THEOREM [](1 = 1)
<1>1. x = 0
<1>2. SUFFICES TRUE
  <2>1. CASE x = 0
  <2>2. QED
<1>3. USE x = 0
<1>4. QED
====";
    let d145_root = "\
---- MODULE D145Root ----
VARIABLE y
I == INSTANCE D145Base WITH x <- y
====";
    compile_from_map(
        &[("D145Base", d145_base), ("D145Root", d145_root)],
        "D145Root",
        &[],
    )
    .expect("D1/D4/D5 substituting VARIABLE into VARIABLE proof steps must pass");

    let invalid_cases = [
        (
            "InvCaseState",
            "Non-constant CASE",
            "\
---- MODULE InvCaseState ----
VARIABLE x
THEOREM [](x = 0)
<1>1. CASE x = 0
<1>2. QED
====",
        ),
        (
            "InvCaseAction",
            "Non-constant CASE",
            "\
---- MODULE InvCaseAction ----
VARIABLE x
THEOREM [](x = 0)
<1>1. CASE x' = 0
<1>2. QED
====",
        ),
        (
            "InvCaseTemp",
            "Non-constant CASE",
            "\
---- MODULE InvCaseTemp ----
VARIABLE x
THEOREM [](x = 0)
<1>1. CASE [](x = 0)
<1>2. QED
====",
        ),
        (
            "InvHaveState",
            "Non-constant TAKE, WITNESS, or HAVE",
            "\
---- MODULE InvHaveState ----
VARIABLE x
THEOREM [](x = 0)
<1>1. HAVE x = 0
<1>2. QED
====",
        ),
        (
            "InvWitnessMulti",
            "Non-constant TAKE, WITNESS, or HAVE",
            "\
---- MODULE InvWitnessMulti ----
VARIABLE x
THEOREM [](x = 0)
<1>1. WITNESS 1, x
<1>2. QED
====",
        ),
        (
            "InvTakeMulti",
            "Non-constant TAKE, WITNESS, or HAVE",
            "\
---- MODULE InvTakeMulti ----
VARIABLE x
THEOREM [](x = 0)
<1>1. TAKE a \\in {1}, b \\in {x}
<1>2. QED
====",
        ),
        (
            "InvDefineCase",
            "Non-constant CASE",
            "\
---- MODULE InvDefineCase ----
VARIABLE x
THEOREM [](x = 0)
<1>1. DEFINE S == x = 0
<1>2. CASE S
<1>3. QED
====",
        ),
        (
            "InvDefineHave",
            "Non-constant TAKE, WITNESS, or HAVE",
            "\
---- MODULE InvDefineHave ----
VARIABLE x
THEOREM [](x = 0)
<1>1. DEFINE S == x = 0
<1>2. HAVE S
<1>3. QED
====",
        ),
        (
            "InvSeqAssume",
            "Non-constant CASE",
            "\
---- MODULE InvSeqAssume ----
VARIABLE x
THEOREM ASSUME [](x = 0) PROVE TRUE
<1>1. CASE x = 0
<1>2. QED
====",
        ),
        (
            "InvSeqProve",
            "Non-constant TAKE, WITNESS, or HAVE",
            "\
---- MODULE InvSeqProve ----
VARIABLE x
THEOREM ASSUME TRUE PROVE [](x = 0)
<1>1. HAVE x = 0
<1>2. QED
====",
        ),
        (
            "InvNewTemp",
            "Non-constant CASE",
            "\
---- MODULE InvNewTemp ----
VARIABLE x
THEOREM ASSUME NEW TEMPORAL f PROVE TRUE
<1>1. CASE x = 0
<1>2. QED
====",
        ),
        (
            "InvNewState",
            "Non-constant CASE",
            "\
---- MODULE InvNewState ----
VARIABLE x
THEOREM ASSUME NEW STATE s PROVE [](x = 0)
<1>1. CASE s = 0
<1>2. QED
====",
        ),
        (
            "InvNestedStmt",
            "Non-constant CASE",
            "\
---- MODULE InvNestedStmt ----
VARIABLE x
THEOREM x = 0
<1>1. [](x = 0)
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
====",
        ),
        (
            "InvSufficesSibling",
            "Non-constant CASE",
            "\
---- MODULE InvSufficesSibling ----
VARIABLE x
THEOREM [](x = 0)
<1>1. SUFFICES x = 0
<1>2. CASE x = 0
<1>3. QED
====",
        ),
        (
            "InvSufficesTempSub",
            "Non-constant CASE",
            "\
---- MODULE InvSufficesTempSub ----
VARIABLE x
THEOREM x = 0
<1>1. SUFFICES [](x = 0)
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
====",
        ),
        (
            "InvNestedCase",
            "Non-constant CASE",
            "\
---- MODULE InvNestedCase ----
VARIABLE x
THEOREM [](x = 0)
<1>1. CASE TRUE
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
====",
        ),
        (
            "InvNestedCaseCond",
            "Non-constant CASE",
            "\
---- MODULE InvNestedCaseCond ----
VARIABLE x
THEOREM x = 0
<1>1. CASE [](x = 0)
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
====",
        ),
        (
            "InvNestedQed",
            "Non-constant CASE",
            "\
---- MODULE InvNestedQed ----
VARIABLE x
THEOREM [](x = 0)
<1>1. QED
  <2>1. CASE x = 0
  <2>2. QED
====",
        ),
        (
            "InvPickTempBody",
            "Non-constant CASE",
            "\
---- MODULE InvPickTempBody ----
VARIABLE x
THEOREM x = 0
<1>1. PICK y \\in {1} : [](x = 0)
  <2>1. CASE x = 0
  <2>2. QED
<1>2. QED
====",
        ),
        (
            "InvPickTempBound",
            "Non-constant bound of temporal PICK",
            "\
---- MODULE InvPickTempBound ----
VARIABLE x
THEOREM x = 0
<1>1. PICK y \\in {x} : [](x = 0)
<1>2. QED
====",
        ),
        (
            "InvTakeTemp",
            "Temporal level",
            "\
---- MODULE InvTakeTemp ----
VARIABLE x
THEOREM x = 0
<1>1. TAKE y \\in [](x = 0)
<1>2. QED
====",
        ),
        (
            "InvWitnessTemp",
            "Temporal level",
            "\
---- MODULE InvWitnessTemp ----
VARIABLE x
THEOREM x = 0
<1>1. WITNESS [](x = 0)
<1>2. QED
====",
        ),
        (
            "InvPickTempSet",
            "Temporal level",
            "\
---- MODULE InvPickTempSet ----
VARIABLE x
THEOREM x = 0
<1>1. PICK y \\in [](x = 0) : y
<1>2. QED
====",
        ),
    ];

    for (mod_name, expected_substr, src) in invalid_cases {
        let err = compile_from_map(&[(mod_name, src)], mod_name, &[])
            .err()
            .unwrap_or_else(|| panic!("invalid proof case '{mod_name}' unexpectedly succeeded"));
        assert!(
            err.message.contains(expected_substr),
            "case '{mod_name}' expected error containing {expected_substr:?}, got {err:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m5_f5_bug_a_b_c_instance_constantness_param_and_submodule_parity() {
    let param_base = "\
---- MODULE ParamBase ----
CONSTANT C
Foo == C = 0
Bar == 0
THEOREM T == [](1 = 1)
<1>1. CASE C = 0
<1>2. QED
====";
    let param_base_only_thm = "\
---- MODULE ParamBaseOnlyThm ----
CONSTANT C
Foo == 0
THEOREM T == [](1 = 1)
<1>1. CASE C = 0
<1>2. QED
====";
    let param_base_no_thm = "\
---- MODULE ParamBaseNoThm ----
CONSTANT C
Foo == C = 0
====";
    let param_base_non_temp = "\
---- MODULE ParamBaseNonTemp ----
CONSTANT C
Foo == C = 0
THEOREM T == 1 = 1
<1>1. CASE C = 0
<1>2. QED
====";
    let param_base2 = "\
---- MODULE ParamBase2 ----
CONSTANT C, D
FooC == C = 0
FooD == D = 0
THEOREM T == [](1 = 1)
<1>1. CASE C = 0
<1>2. QED
====";
    let param_base_thm_goal_c = "\
---- MODULE ParamBaseThmGoalC ----
CONSTANT C
THEOREM T == [](C = 0)
====";
    let base_anon_thm_c = "\
---- MODULE BaseAnonThmC ----
CONSTANT C
THEOREM [](C = 0)
====";
    let param_base_plain = "\
---- MODULE ParamBasePlain ----
CONSTANT C
Foo == C = 0
THEOREM [](1 = 1)
<1>1. C = 0
<1>2. QED
====";
    let param_base_noproof = "\
---- MODULE BaseNoProof ----
CONSTANT C
Foo == C = 0
THEOREM [](1 = 1)
====";
    let param_mid = "\
---- MODULE ParamMid ----
EXTENDS Naturals
CONSTANT K
I(p) == INSTANCE ParamBase WITH C <- p
Helper(z) == z + 1
MidFoo(p) == I(p)!Foo
MidFixed == I(K)!Foo
====";

    // Bug A: valid cases (must compile)
    let bug_a_valid: &[(&str, &str)] = &[
        (
            "ParamInst_Uninst",
            "---- MODULE ParamInst_Uninst ----\nVARIABLE y\nI(p) == INSTANCE ParamBase WITH C <- p\nInit == y = 0\nNext == y' = y\n====",
        ),
        (
            "ParamInst_CalledConst",
            "---- MODULE ParamInst_CalledConst ----\nVARIABLE y\nI(p) == INSTANCE ParamBase WITH C <- p\nInv == I(0)!Foo\n====",
        ),
        (
            "ParamInst_Direct_Const",
            "---- MODULE ParamInst_Direct_Const ----\nVARIABLE y\nI(C) == INSTANCE ParamBase\nInv == I(0)!Foo\n====",
        ),
        (
            "A2_CalledBar_Var",
            "---- MODULE A2_CalledBar_Var ----\nVARIABLE y\nI(p) == INSTANCE ParamBase WITH C <- p\nInv == I(y)!Bar = 0\n====",
        ),
        (
            "A3_Const_Var_FooC",
            "---- MODULE A3_Const_Var_FooC ----\nVARIABLE y\nI(p, q) == INSTANCE ParamBase2 WITH C <- p, D <- q\nInv == I(0, y)!FooC\n====",
        ),
        (
            "A3_Var_Const_FooD",
            "---- MODULE A3_Var_Const_FooD ----\nVARIABLE y\nI(p, q) == INSTANCE ParamBase2 WITH C <- p, D <- q\nInv == I(y, 0)!FooD\n====",
        ),
        (
            "A7_Let_UnusedOp",
            "---- MODULE A7_Let_UnusedOp ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBase WITH C <- p IN M!Foo\nInit == y = 0\n====",
        ),
        (
            "S1_Param_OnlyThm_Foo",
            "---- MODULE S1_Param_OnlyThm_Foo ----\nVARIABLE y\nI(p) == INSTANCE ParamBaseOnlyThm WITH C <- p\nInv == I(y)!Foo = 0\n====",
        ),
        (
            "S2_Let_OnlyThm_UnusedM",
            "---- MODULE S2_Let_OnlyThm_UnusedM ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBaseOnlyThm WITH C <- p IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "S2b_LetDirect_OnlyThm",
            "---- MODULE S2b_LetDirect_OnlyThm ----\nVARIABLE y\nOp(C) == LET M == INSTANCE ParamBaseOnlyThm IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "Test_A_LetAnonThmC",
            "---- MODULE Test_A_LetAnonThmC ----\nVARIABLE y\nOp(p) == LET M == INSTANCE BaseAnonThmC WITH C <- p IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "Diag_ParamNoThm_Var",
            "---- MODULE Diag_ParamNoThm_Var ----\nVARIABLE y\nI(p) == INSTANCE ParamBaseNoThm WITH C <- p\nInv == I(y)!Foo\n====",
        ),
        (
            "Diag_ParamNonTempThm_Var",
            "---- MODULE Diag_ParamNonTempThm_Var ----\nVARIABLE y\nI(p) == INSTANCE ParamBaseNonTemp WITH C <- p\nInv == I(y)!Foo\n====",
        ),
        (
            "Diag_ParamNoThm_Var_Let",
            "---- MODULE Diag_ParamNoThm_Var_Let ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBaseNoThm WITH C <- p IN M!Foo\nInv == Op(y)\n====",
        ),
    ];

    let shared_mods = [
        ("ParamBase", param_base),
        ("ParamBaseOnlyThm", param_base_only_thm),
        ("ParamBaseNoThm", param_base_no_thm),
        ("ParamBaseNonTemp", param_base_non_temp),
        ("ParamBase2", param_base2),
        ("ParamBaseThmGoalC", param_base_thm_goal_c),
        ("BaseAnonThmC", base_anon_thm_c),
        ("ParamBasePlain", param_base_plain),
        ("BaseNoProof", param_base_noproof),
        ("ParamMid", param_mid),
    ];

    for &(name, src) in bug_a_valid {
        let mut mods = shared_mods.to_vec();
        mods.push((name, src));
        compile_from_map(&mods, name, &[])
            .unwrap_or_else(|e| panic!("Bug A valid case '{name}' unexpectedly failed: {e:?}"));
    }

    // Bug A: invalid cases (must fail)
    let bug_a_invalid: &[(&str, &str)] = &[
        (
            "ParamInst_CalledVar",
            "---- MODULE ParamInst_CalledVar ----\nVARIABLE y\nI(p) == INSTANCE ParamBase WITH C <- p\nInv == I(y)!Foo\n====",
        ),
        (
            "ParamInst_Direct_Var",
            "---- MODULE ParamInst_Direct_Var ----\nVARIABLE y\nI(C) == INSTANCE ParamBase\nInv == I(y)!Foo\n====",
        ),
        (
            "Diag_ParamTempThm_Var_Let",
            "---- MODULE Diag_ParamTempThm_Var_Let ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBase WITH C <- p IN M!Foo\nInv == Op(y)\n====",
        ),
        (
            "T_LetDirectC",
            "---- MODULE T_LetDirectC ----\nVARIABLE y\nOp(C) == LET M == INSTANCE ParamBase IN M!Foo\nInv == Op(y)\n====",
        ),
        (
            "LetDirectUnusedM",
            "---- MODULE LetDirectUnusedM ----\nVARIABLE y\nOp(C) == LET M == INSTANCE ParamBase IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "LetLocalCUnusedM",
            "---- MODULE LetLocalCUnusedM ----\nVARIABLE y\nOp(p) == LET C == p M == INSTANCE ParamBase IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "A3_Const_Var_FooD",
            "---- MODULE A3_Const_Var_FooD ----\nVARIABLE y\nI(p, q) == INSTANCE ParamBase2 WITH C <- p, D <- q\nInv == I(0, y)!FooD\n====",
        ),
        (
            "A4_WithExpr_Var",
            "---- MODULE A4_WithExpr_Var ----\nEXTENDS Naturals\nVARIABLE y\nI(p) == INSTANCE ParamBase WITH C <- p + 1\nInv == I(y)!Foo\n====",
        ),
        (
            "A6_MultiHop_MidFoo_Var",
            "---- MODULE A6_MultiHop_MidFoo_Var ----\nVARIABLE y\nM(q) == INSTANCE ParamMid WITH K <- q\nInv == M(y)!MidFoo(y)\n====",
        ),
        (
            "A6_MultiHop_MidFixed_Var",
            "---- MODULE A6_MultiHop_MidFixed_Var ----\nVARIABLE y\nM(q) == INSTANCE ParamMid WITH K <- q\nInv == M(y)!MidFixed\n====",
        ),
        (
            "A7_Let_CalledVar_UnusedM",
            "---- MODULE A7_Let_CalledVar_UnusedM ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBase WITH C <- p IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "A8_ParamPlainStep_Var",
            "---- MODULE A8_ParamPlainStep_Var ----\nVARIABLE y\nI(p) == INSTANCE ParamBasePlain WITH C <- p\nInv == I(y)!Foo\n====",
        ),
        (
            "S3_Let_Unparam_OnlyThm",
            "---- MODULE S3_Let_Unparam_OnlyThm ----\nVARIABLE y\nOp == LET M == INSTANCE ParamBaseOnlyThm WITH C <- y IN 0\nInv == Op = 0\n====",
        ),
        (
            "S5_Let_ThmGoalC",
            "---- MODULE S5_Let_ThmGoalC ----\nVARIABLE y\nOp(p) == LET M == INSTANCE ParamBaseThmGoalC WITH C <- p IN 0\nInv == Op(y) = 0\n====",
        ),
        (
            "T_ThmGoalC_Param",
            "---- MODULE T_ThmGoalC_Param ----\nVARIABLE y\nI(p) == INSTANCE ParamBaseThmGoalC WITH C <- p\nProp == I(y)!T\n====",
        ),
        (
            "P_NoProof_Foo",
            "---- MODULE P_NoProof_Foo ----\nVARIABLE y\nI(p) == INSTANCE BaseNoProof WITH C <- p\nInv == I(y)!Foo\n====",
        ),
    ];

    for &(name, src) in bug_a_invalid {
        let mut mods = shared_mods.to_vec();
        mods.push((name, src));
        compile_from_map(&mods, name, &[]).expect_err(&format!(
            "Bug A invalid case '{name}' unexpectedly succeeded"
        ));
    }

    // Bug B: non-constant module detection & proof-step parity
    let b_local_temp = "\
---- MODULE B_LocalTemp ----
LOCAL Foo == [](1 = 1)
Bar == 1
====";
    let b_named_thm = "\
---- MODULE B_NamedThm ----
CONSTANT C
THEOREM T == [](1 = 1)
Bar == C = 0
====";
    let b_anon_thm = "\
---- MODULE B_AnonThm ----
THEOREM [](1 = 1)
Bar == 1
====";
    let b_op_temp = "\
---- MODULE B_OpTempNoC ----
Foo == [](1 = 1)
Bar == 1
====";

    let bug_b_invalid_bases: &[(&str, &str)] = &[
        (
            "Inst_PlainStep_Var",
            "---- MODULE B_InstPlain ----\nCONSTANT C\nTHEOREM [](1 = 1)\n<1>1. C = 0\n<1>2. QED\n====",
        ),
        (
            "Step_Suffices_SubCase_Var",
            "---- MODULE B_SuffSub ----\nCONSTANT C\nTHEOREM [](1 = 1)\n<1>1. SUFFICES TRUE\n  <2>1. CASE C = 0\n  <2>2. QED\n<1>2. QED\n====",
        ),
        (
            "Step_Pick_ConstBody_Var",
            "---- MODULE B_PickBody ----\nCONSTANT C\nTHEOREM [](1 = 1)\n<1>1. PICK z \\in {C} : z = 0\n<1>2. QED\n====",
        ),
        (
            "Step_Use_Expr_Var",
            "---- MODULE B_UseExpr ----\nCONSTANT C\nTHEOREM [](1 = 1)\n<1>1. USE C = 0\n<1>2. QED\n====",
        ),
        (
            "Step_Use_Def_Var",
            "---- MODULE B_UseDef ----\nCONSTANT C\nOp == C = 0\nTHEOREM [](1 = 1)\n<1>1. USE DEF Op\n<1>2. QED\n====",
        ),
        (
            "Hide_Def_Var",
            "---- MODULE B_HideDef ----\nCONSTANT C\nOp == C = 0\nTHEOREM [](1 = 1)\n<1>1. HIDE DEF Op\n<1>2. QED\n====",
        ),
        (
            "Hide_AssumeFact_Var",
            "---- MODULE B_HideAssume ----\nCONSTANT C\nASSUME A == C = 0\nTHEOREM [](1 = 1)\n<1>1. HIDE A\n<1>2. QED\n====",
        ),
        (
            "By_Expr_Step_Var",
            "---- MODULE B_ByExpr ----\nCONSTANT C\nTHEOREM [](1 = 1)\n<1>1. TRUE BY C = 0\n<1>2. QED\n====",
        ),
        (
            "By_Def_Step_Var",
            "---- MODULE B_ByDef ----\nCONSTANT C\nOp == C = 0\nTHEOREM [](1 = 1)\n<1>1. TRUE BY DEF Op\n<1>2. QED\n====",
        ),
        (
            "G13_Thm_Define_Prime_Unused",
            "---- MODULE B_G13 ----\nCONSTANT C\nTHEOREM 1 = 1\n<1>1. DEFINE D == 1' = 1\n<1>2. QED\n====",
        ),
        (
            "E1_Op_BoxTrue_UnusedC_Var",
            "---- MODULE B_E1 ----\nCONSTANT C\nOp == [](TRUE)\n====",
        ),
        (
            "B4_Thm_Box_True_NoProof_Var",
            "---- MODULE B_B4 ----\nCONSTANT C\nTHEOREM [](TRUE)\n====",
        ),
        (
            "B_LocalAction",
            "---- MODULE B_LocalAct ----\nCONSTANT C\nLOCAL Loc == (1 = 1)'\n====",
        ),
        (
            "B_NewState",
            "---- MODULE B_NewSt ----\nCONSTANT C\nTHEOREM ASSUME NEW STATE s PROVE s = s\n====",
        ),
        (
            "B_NonTemp_NewState_Step",
            "---- MODULE B_NonTempNewSt ----\nCONSTANT C\nTHEOREM 1 = 1\n<1>1. ASSUME NEW STATE s PROVE s = s\n<1>2. QED\n====",
        ),
        (
            "T_MidInst_OpTemp",
            "---- MODULE B_MidInstOp ----\nCONSTANT C\nS == INSTANCE B_OpTempNoC\nOp == C = 0\n====",
        ),
        (
            "T_LocalInstOpTemp",
            "---- MODULE B_LocalInstOp ----\nCONSTANT C\nLOCAL S == INSTANCE B_OpTempNoC\nOp == C = 0\n====",
        ),
        (
            "T_Mid_UseThmBy",
            "---- MODULE B_MidUseBy ----\nCONSTANT C\nS == INSTANCE B_NamedThm WITH C <- 1\nTHEOREM T2 == C = 0\nPROOF BY S!T\n====",
        ),
        (
            "T_Mid_UseThmOp",
            "---- MODULE B_MidUseOp ----\nCONSTANT C\nS == INSTANCE B_NamedThm WITH C <- 1\nOp == C = 0 /\\ S!T\n====",
        ),
    ];

    for &(case_name, base_src) in bug_b_invalid_bases {
        let base_mod = base_src
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        let root_var_name = format!("Root_{case_name}");
        let root_const_name = format!("RootConst_{case_name}");
        let root_var = format!(
            "---- MODULE {root_var_name} ----\nVARIABLE y\nI == INSTANCE {base_mod} WITH C <- y\n===="
        );
        let root_const = format!(
            "---- MODULE {root_const_name} ----\nI == INSTANCE {base_mod} WITH C <- 1\n===="
        );
        let mut mods = vec![
            ("B_LocalTemp", b_local_temp),
            ("B_NamedThm", b_named_thm),
            ("B_AnonThm", b_anon_thm),
            ("B_OpTempNoC", b_op_temp),
            (base_mod, base_src),
        ];
        let mut mods_var = mods.clone();
        mods_var.push((&root_var_name, &root_var));
        compile_from_map(&mods_var, &root_var_name, &[])
            .expect_err(&format!("Bug B case '{case_name}' with C <- y must fail"));
        mods.push((&root_const_name, &root_const));
        compile_from_map(&mods, &root_const_name, &[]).unwrap_or_else(|e| {
            panic!("Bug B control '{case_name}' with C <- 1 unexpectedly failed: {e:?}")
        });
    }

    // Bug B: G4 higher-order CONSTANT in non-constant module
    let g4_base = "\
---- MODULE G4Base ----
EXTENDS Naturals
CONSTANT F(_)
Foo == F(1)
BoxTrue == [](TRUE)
====";
    let g4_root = "\
---- MODULE G4Root ----
EXTENDS Naturals
VARIABLE y
Bar(z) == z + y
I == INSTANCE G4Base WITH F <- Bar
====";
    compile_from_map(&[("G4Base", g4_base), ("G4Root", g4_root)], "G4Root", &[])
        .expect_err("G4 higher-order state op substituted into non-constant module must fail");

    // Bug B: constant controls (must pass with C <- y)
    let bug_b_const_controls: &[(&str, &str)] = &[
        (
            "F24_TopUseTemp",
            "---- MODULE B_F24 ----\nCONSTANT C\nUSE [](TRUE)\nOp == C = 0\n====",
        ),
        (
            "I1_LetUnusedTemp",
            "---- MODULE B_I1 ----\nCONSTANT C\nOp == LET L == [](TRUE) IN C = 0\n====",
        ),
        (
            "J4_ProofLetUnusedPrime",
            "---- MODULE B_J4 ----\nCONSTANT C\nTHEOREM 1 = 1\n<1>1. LET L == 1' = 1 IN TRUE\n<1>2. QED\n====",
        ),
        (
            "Test_B_NewConst",
            "---- MODULE B_NewConst ----\nCONSTANT C\nTHEOREM ASSUME NEW CONSTANT d PROVE d = C\n====",
        ),
        (
            "T_Mid_LocalTemp",
            "---- MODULE B_MidLocalTemp ----\nCONSTANT C\nS == INSTANCE B_LocalTemp\nOp == C = 0 /\\ S!Bar = 1\n====",
        ),
        (
            "T_MidInst_NamedThm",
            "---- MODULE B_MidNamedThm ----\nCONSTANT C\nS == INSTANCE B_NamedThm WITH C <- 1\nOp == C = 0\n====",
        ),
        (
            "T_Mid_AnonThm",
            "---- MODULE B_MidAnonThm ----\nCONSTANT C\nS == INSTANCE B_AnonThm\nOp == C = 0\n====",
        ),
        (
            "T_Mid_LetOpTemp",
            "---- MODULE B_MidLetOpTemp ----\nCONSTANT C\nOp == LET S == INSTANCE B_OpTempNoC IN C = 0\n====",
        ),
        (
            "E23_UninstSubTemp",
            "---- MODULE B_E23 ----\nCONSTANT C\n  ---- MODULE Sub ----\n  Foo == [](TRUE)\n  ====\nOp == C = 0\n====",
        ),
    ];

    for &(case_name, base_src) in bug_b_const_controls {
        let base_mod = base_src
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        let root_ok_name = format!("RootOk_{case_name}");
        let root_var = format!(
            "---- MODULE {root_ok_name} ----\nVARIABLE y\nI == INSTANCE {base_mod} WITH C <- y\n===="
        );
        compile_from_map(
            &[
                ("B_LocalTemp", b_local_temp),
                ("B_NamedThm", b_named_thm),
                ("B_AnonThm", b_anon_thm),
                ("B_OpTempNoC", b_op_temp),
                (base_mod, base_src),
                (&root_ok_name, &root_var),
            ],
            &root_ok_name,
            &[],
        )
        .unwrap_or_else(|e| panic!("Bug B constant control '{case_name}' failed: {e:?}"));
    }

    // Bug C: nested Submodule isolation
    let submod_valid_cases: &[(&str, &str, &str)] = &[
        (
            "BugHyp_InstSubmod_Var",
            "\
---- MODULE InstSubBase ----
CONSTANT C
  ---- MODULE Sub ----
  THEOREM [](1 = 1)
  <1>1. CASE C = 0
  <1>2. QED
  ====
====",
            "---- MODULE BugHyp_InstSubmod_Var ----\nVARIABLE y\nI == INSTANCE InstSubBase WITH C <- y\n====",
        ),
        (
            "C1_NestedSub",
            "\
---- MODULE InstSubNest ----
CONSTANT C
  ---- MODULE Sub1 ----
  Op1 == C = 0
    ---- MODULE Sub2 ----
    THEOREM [](1 = 1)
    <1>1. CASE C = 0
    <1>2. QED
    ====
  ====
====",
            "---- MODULE C1_NestedSub ----\nVARIABLE y\nI == INSTANCE InstSubNest WITH C <- y\n====",
        ),
        (
            "Test_C_OuterDefC_WithY",
            "\
---- MODULE InstSubOuterDefC ----
CONSTANT C
x == C
  ---- MODULE Sub ----
  THEOREM [](1 = 1)
  <1>1. CASE x = 0
  <1>2. QED
  ====
====",
            "---- MODULE Test_C_OuterDefC_WithY ----\nVARIABLE y\nI == INSTANCE InstSubOuterDefC WITH C <- y\n====",
        ),
        (
            "Test_C_SubExt_WithY",
            "\
---- MODULE InstSubExt ----
CONSTANT C
  ---- MODULE Sub1 ----
  Op1 == C = 0
  ====
  ---- MODULE Sub2 ----
  EXTENDS Sub1
  THEOREM [](1 = 1)
  <1>1. CASE Op1
  <1>2. QED
  ====
====",
            "---- MODULE Test_C_SubExt_WithY ----\nVARIABLE y\nI == INSTANCE InstSubExt WITH C <- y\n====",
        ),
        (
            "S6_SubVarOnly_Inst",
            "\
---- MODULE Base_SubVarOnly ----
CONSTANT C
  ---- MODULE Sub ----
  VARIABLE v
  Op == v = 0
  ====
Foo == C = 0
====",
            "---- MODULE S6_SubVarOnly_Inst ----\nVARIABLE y\nI == INSTANCE Base_SubVarOnly WITH C <- y\n====",
        ),
    ];

    for &(case_name, base_src, root_src) in submod_valid_cases {
        let base_mod = base_src
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        compile_from_map(
            &[(base_mod, base_src), (case_name, root_src)],
            case_name,
            &[],
        )
        .unwrap_or_else(|e| panic!("Bug C valid case '{case_name}' failed: {e:?}"));
    }

    let submod_invalid_cases: &[(&str, &str, &str)] = &[
        (
            "Diag_InstSubmod_InnerVar",
            "\
---- MODULE InstSubInnerVar ----
CONSTANT C
  ---- MODULE Sub ----
  VARIABLE v
  THEOREM [](1 = 1)
  <1>1. CASE v = 0
  <1>2. QED
  ====
====",
            "---- MODULE Diag_InstSubmod_InnerVar ----\nVARIABLE y\nI == INSTANCE InstSubInnerVar WITH C <- y\n====",
        ),
        (
            "Test_C_OuterVar_With1",
            "\
---- MODULE InstSubOuterVar ----
VARIABLE v
  ---- MODULE Sub ----
  THEOREM [](1 = 1)
  <1>1. CASE v = 0
  <1>2. QED
  ====
====",
            "---- MODULE Test_C_OuterVar_With1 ----\nI == INSTANCE InstSubOuterVar WITH v <- 1\n====",
        ),
        (
            "C2_InnerInstSub",
            "\
---- MODULE InstSubWithInnerInst ----
CONSTANT C
  ---- MODULE Sub ----
  THEOREM [](1 = 1)
  <1>1. CASE C = 0
  <1>2. QED
  ====
S == INSTANCE Sub
====",
            "---- MODULE C2_InnerInstSub ----\nVARIABLE y\nI == INSTANCE InstSubWithInnerInst WITH C <- y\n====",
        ),
        (
            "I6_InstSubTemp",
            "\
---- MODULE InstSubTemp ----
CONSTANT C
  ---- MODULE Sub ----
  Foo == [](1 = 1)
  ====
S == INSTANCE Sub
====",
            "---- MODULE I6_InstSubTemp ----\nVARIABLE y\nI == INSTANCE InstSubTemp WITH C <- y\n====",
        ),
    ];

    for &(case_name, base_src, root_src) in submod_invalid_cases {
        let base_mod = base_src
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        compile_from_map(
            &[(base_mod, base_src), (case_name, root_src)],
            case_name,
            &[],
        )
        .expect_err(&format!(
            "Bug C invalid case '{case_name}' unexpectedly succeeded"
        ));
    }

    let root_sub = "\
---- MODULE RootSub ----
CONSTANT C
VARIABLE y
  ---- MODULE Sub ----
  THEOREM [](1 = 1)
  <1>1. CASE C = 0
  <1>2. QED
  ====
I == INSTANCE Sub WITH C <- y
====";
    compile_from_map(&[("RootSub", root_sub)], "RootSub", &[])
        .expect_err("RootSub instantiating Submodule with C <- y must fail");
}

#[test]
#[allow(clippy::too_many_lines)]
fn f6_sema_instance_assume_submod_bare_param_and_proof_step_parity() {
    // 1. Non-constant / named ASSUME inside INSTANCE.
    let assume_cases = [
        (
            "AssumeTemp",
            "---- MODULE AssumeTemp ----\nCONSTANT C\nASSUME [](C = 0)\nFoo == C = 0\n====",
            "MainAssumeTemp",
            "---- MODULE MainAssumeTemp ----\nVARIABLE y\nI == INSTANCE AssumeTemp WITH C <- y\nInv == I!Foo\n====",
        ),
        (
            "AssumeNamedAct",
            "---- MODULE AssumeNamedAct ----\nCONSTANT C\nASSUME A == C' = C\nFoo == C = 0\n====",
            "MainAssumeNamedAct",
            "---- MODULE MainAssumeNamedAct ----\nVARIABLE y\nI == INSTANCE AssumeNamedAct WITH C <- y\nInv == I!Foo\n====",
        ),
        (
            "AssumeNamedTemp",
            "---- MODULE AssumeNamedTemp ----\nASSUME A == [](1 = 1)\nFoo == 1 = 1\n====",
            "MainAssumeNamedTemp",
            "---- MODULE MainAssumeNamedTemp ----\nI == INSTANCE AssumeNamedTemp\nInv == I!Foo\n====",
        ),
        (
            "AssumeUnnamedAct",
            "---- MODULE AssumeUnnamedAct ----\nVARIABLE x\nASSUME x' = x\nFoo == x = 0\n====",
            "MainAssumeUnnamedAct",
            "---- MODULE MainAssumeUnnamedAct ----\nVARIABLE x\nI == INSTANCE AssumeUnnamedAct\nInv == I!Foo\n====",
        ),
    ];
    for (sub_name, sub_src, main_name, main_src) in assume_cases {
        let res = compile_from_map(
            &[(sub_name, sub_src), (main_name, main_src)],
            main_name,
            &[],
        );
        assert!(
            res.is_err(),
            "non-constant or named ASSUME in instantiated module {main_name} must fail SANY check"
        );
    }
    compile_from_map(
        &[
            (
                "AssumeConst",
                "---- MODULE AssumeConst ----\nCONSTANT C\nASSUME C = 0\nFoo == C = 0\n====",
            ),
            (
                "MainAssumeVarCtrl",
                "---- MODULE MainAssumeVarCtrl ----\nVARIABLE y\nI == INSTANCE AssumeConst WITH C <- y\nInv == I!Foo\n====",
            ),
        ],
        "MainAssumeVarCtrl",
        &[],
    )
    .expect("unnamed state-level ASSUME C = 0 inside INSTANCE WITH C <- y must pass");

    // 2. Inner `S == INSTANCE Sub` proof steps under outer `WITH C <- y`.
    let inner_sub = "---- MODULE InnerSub ----\nOp(a) == a + 1\n====";
    for (name, inst_sub_src) in [
        (
            "InstSub_UseExpr",
            "---- MODULE InstSub ----\nEXTENDS Integers\nCONSTANT C\nS == INSTANCE InnerSub\nTHEOREM [](C = 0)\n<1>1. USE S!Op(C) = 1\n<1>2. QED\nFoo == C\n====",
        ),
        (
            "InstSub_Pick",
            "---- MODULE InstSub ----\nEXTENDS Integers\nCONSTANT C\nS == INSTANCE InnerSub\nTHEOREM [](C = 0)\n<1>1. PICK z \\in {S!Op(C)} : z = 1\n<1>2. QED\nFoo == C\n====",
        ),
        (
            "InstSub_PlainStep",
            "---- MODULE InstSub ----\nEXTENDS Integers\nCONSTANT C\nS == INSTANCE InnerSub\nTHEOREM [](C = 0)\n<1>1. S!Op(C) = 1\n<1>2. QED\nFoo == C\n====",
        ),
    ] {
        let main_src = "---- MODULE MainInstSub ----\nVARIABLE y\nI == INSTANCE InstSub WITH C <- y\nInv == I!Foo = 0\n====";
        let res = compile_from_map(
            &[
                ("InnerSub", inner_sub),
                ("InstSub", inst_sub_src),
                ("MainInstSub", main_src),
            ],
            "MainInstSub",
            &[],
        );
        assert!(
            res.is_err(),
            "{name} must fail with SANY non-constant instance error"
        );
    }

    // 3. PassBase_BareC: parameterized instance with unused temporal theorem `THEOREM T == [](C = 0)`.
    let pass_base = "---- MODULE PassBase ----\nCONSTANT C\nFoo == C\nTHEOREM T == [](C = 0)\n====";
    let pass_mid = "---- MODULE PassMid ----\nI(C) == INSTANCE PassBase\n====";
    let pass_main = "---- MODULE PassMain ----\nEXTENDS Integers\nVARIABLE y\nM == INSTANCE PassMid\nInit == y = 0\nNext == y' = y\nInv == M!I(y)!Foo = 0\n====";
    compile_from_map(
        &[
            ("PassBase", pass_base),
            ("PassMid", pass_mid),
            ("PassMain", pass_main),
        ],
        "PassMain",
        &[],
    )
    .expect("PassBase_BareC with unused temporal theorem must pass");
    let pass_main_use_thm = "---- MODULE PassMainUseThm ----\nVARIABLE y\nM == INSTANCE PassMid\nInit == y = 0\nNext == y' = y\nProp == M!I(y)!T\n====";
    assert!(
        compile_from_map(
            &[
                ("PassBase", pass_base),
                ("PassMid", pass_mid),
                ("PassMainUseThm", pass_main_use_thm),
            ],
            "PassMainUseThm",
            &[],
        )
        .is_err(),
        "invoking M!I(y)!T on temporal theorem with non-constant arg must fail"
    );

    // 4. `!:` selector chaining must be rejected.
    for (mod_name, body) in [
        (
            "ColonChainStep",
            "THEOREM 1 = 1\n<1>1. 1 + 2 = 3\n<1>2. BY <1>1!:!1\n<1>3. QED",
        ),
        (
            "ColonAfterSel",
            "THEOREM 1 = 1\n<1>1. 1 + 2 = 3\n<1>2. BY <1>1!1!:\n<1>3. QED",
        ),
    ] {
        let src = format!("---- MODULE {mod_name} ----\nEXTENDS Integers\n{body}\n====");
        assert!(
            compile_from_map(&[(mod_name, &src)], mod_name, &[]).is_err(),
            "{mod_name} invalid `!:` selector chaining must fail"
        );
    }

    // 5. Action-level step priming `(<1>1)'` must be rejected.
    let step_prime = "---- MODULE ActionStepPrime ----\nVARIABLE x\nTHEOREM x' = x\n<1>1. x' = x\n<1>2. (<1>1)'\n<1>3. QED\n====";
    assert!(
        compile_from_map(&[("ActionStepPrime", step_prime)], "ActionStepPrime", &[]).is_err(),
        "priming an Action-level proof step reference (<1>1)' must fail"
    );

    // 6. SameNameDiffArity_CfgAssigned: `CONSTANT C(_)` in Main with `INSTANCE Base WITH C <- 0`.
    let arity_base = "---- MODULE ArityBase ----\nCONSTANT C\nFoo == C\n====";
    let arity_main = "---- MODULE ArityMain ----\nCONSTANT C(_)\nI == INSTANCE ArityBase WITH C <- 0\nInv == I!Foo = 0\n====";
    assert!(
        compile_from_map(
            &[("ArityBase", arity_base), ("ArityMain", arity_main)],
            "ArityMain",
            &[],
        )
        .is_err(),
        "WITH C <- 0 when Main declares CONSTANT C(_) must fail SANY collision check"
    );

    // 7. RECURSIVE & LET RECURSIVE temporal parameter rejection + action parameter control.
    let rec_temp = "---- MODULE RecTemp ----\nVARIABLE x\nRECURSIVE R(_)\nR(a) == IF a THEN R(FALSE) ELSE TRUE\nProp == R([](x = 0))\n====";
    assert!(
        compile_from_map(&[("RecTemp", rec_temp)], "RecTemp", &[]).is_err(),
        "top-level RECURSIVE applied to temporal argument must fail"
    );
    let let_rec_temp = "---- MODULE LetRecTemp ----\nVARIABLE x\nProp == LET RECURSIVE R(_) R(a) == IF a THEN R(FALSE) ELSE TRUE IN R([](x = 0))\n====";
    assert!(
        compile_from_map(&[("LetRecTemp", let_rec_temp)], "LetRecTemp", &[]).is_err(),
        "LET RECURSIVE applied to temporal argument must fail"
    );
    let let_rec_act = "---- MODULE LetRecAct ----\nVARIABLE x\nAct == LET RECURSIVE R(_) R(a) == IF a THEN R(FALSE) ELSE TRUE IN R(x' = x)\n====";
    compile_from_map(&[("LetRecAct", let_rec_act)], "LetRecAct", &[])
        .expect("LET RECURSIVE applied to action argument must succeed");
}

#[test]
fn f6_iter2_param_instance_unused_temporal_proof_and_used_thm_parity() {
    for (base_name, thm_line) in [
        ("PassBaseObv", "THEOREM T == [](C = 0) OBVIOUS"),
        ("PassBaseByDef", "THEOREM T == [](C = 0) BY DEF Foo"),
        (
            "PassBaseLemmaQED",
            "LEMMA L == [](C = 0)\n<1>1. C = 0 OBVIOUS\n<1> QED OBVIOUS",
        ),
        ("PassBaseUnrelatedTemp", "THEOREM T == []TRUE OBVIOUS"),
    ] {
        let base_src =
            format!("---- MODULE {base_name} ----\nCONSTANT C\nFoo == C\n{thm_line}\n====");
        let main_src = format!(
            "---- MODULE Main ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE {base_name}\nInit == y = 0\nNext == UNCHANGED y\nInv == I(y)!Foo = 0\n===="
        );
        compile_from_map(&[("Main", &main_src), (base_name, &base_src)], "Main", &[])
            .unwrap_or_else(|e| panic!("{base_name} unused temporal theorem must pass: {e:?}"));
    }

    // Referenced temporal theorem inside parameterized INSTANCE must still reject (150).
    let base_obv =
        "---- MODULE BaseObv ----\nCONSTANT C\nFoo == C\nTHEOREM T == [](C = 0) OBVIOUS\n====";
    let used_thm = "---- MODULE UsedThm ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE BaseObv\nInit == y = 0\nNext == UNCHANGED y\nProp == I(y)!T\n====";
    assert!(
        compile_from_map(
            &[("UsedThm", used_thm), ("BaseObv", base_obv)],
            "UsedThm",
            &[]
        )
        .is_err(),
        "Used temporal theorem I(y)!T must fail level validation"
    );

    // Non-constant ASSUME still rejects bare parameter pass-through.
    let base_assume = "---- MODULE BaseAssumeTemp ----\nCONSTANT C\nFoo == C\nASSUME []TRUE\n====";
    let main_assume = "---- MODULE MainAssume ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE BaseAssumeTemp\nInv == I(y)!Foo = 0\n====";
    assert!(
        compile_from_map(
            &[("MainAssume", main_assume), ("BaseAssumeTemp", base_assume)],
            "MainAssume",
            &[],
        )
        .is_err(),
        "Non-constant ASSUME must still reject parameterized bare pass-through"
    );

    // Pure constant Base with Foo == C = 0 passes (no temporal theorem), while adding a temporal
    // theorem rejects non-bare-pass-through Foo == C = 0 (ParamInst_CalledVar).
    let base_ceq0_pure = "---- MODULE BaseCEq0Pure ----\nCONSTANT C\nFoo == C = 0\n====";
    let main_ceq0_pure = "---- MODULE MainCEq0Pure ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE BaseCEq0Pure\nInv == I(y)!Foo\n====";
    compile_from_map(
        &[
            ("MainCEq0Pure", main_ceq0_pure),
            ("BaseCEq0Pure", base_ceq0_pure),
        ],
        "MainCEq0Pure",
        &[],
    )
    .expect("Pure constant module Foo == C = 0 must accept state parameter y");

    let base_ceq0 =
        "---- MODULE BaseCEq0 ----\nCONSTANT C\nFoo == C = 0\nTHEOREM T == []TRUE OBVIOUS\n====";
    let main_ceq0 = "---- MODULE MainCEq0 ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE BaseCEq0\nInv == I(y)!Foo\n====";
    assert!(
        compile_from_map(
            &[("MainCEq0", main_ceq0), ("BaseCEq0", base_ceq0)],
            "MainCEq0",
            &[],
        )
        .is_err(),
        "Non-bare-pass-through Foo == C = 0 with temporal theorem must reject non-constant parameter y"
    );

    // Invalid level violation inside proof body in Base still rejects.
    let base_bad_proof = "---- MODULE BaseBadProof ----\nCONSTANT C\nFoo == C\nTHEOREM T == [](C' = 0) OBVIOUS\n====";
    let main_bad_proof = "---- MODULE MainBadProof ----\nEXTENDS Integers\nVARIABLE y\nI(C) == INSTANCE BaseBadProof\nInv == I(y)!Foo = 0\n====";
    assert!(
        compile_from_map(
            &[
                ("MainBadProof", main_bad_proof),
                ("BaseBadProof", base_bad_proof),
            ],
            "MainBadProof",
            &[],
        )
        .is_err(),
        "Invalid prime in theorem inside Base must fail"
    );
}

#[test]
fn f6_iter11_extern_module_transitive_user_extends() {
    let dir = temp_dir("ext_transitive");
    let dir_a = dir.join("dir_a");
    let dir_b = dir.join("dir_b");
    let dir_c = dir.join("dir_c");
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();
    std::fs::create_dir_all(&dir_c).unwrap();

    let helper_sub_path = dir_c.join("HelperSub.tla");
    let helper_mod_path = dir_c.join("HelperMod.tla");
    let ext_trans_path = dir_b.join("ExtTrans.tla");
    let root_path = dir_a.join("RootTrans.tla");

    std::fs::write(
        &helper_sub_path,
        "---- MODULE HelperSub ----\nEXTENDS Naturals\nSubVal == 40\n====\n",
    )
    .unwrap();
    std::fs::write(
        &helper_mod_path,
        "---- MODULE HelperMod ----\nEXTENDS HelperSub\nLOCAL Priv == 2\nHelperOp(n) == n + Priv\nHelperVal == HelperOp(SubVal)\n====\n",
    )
    .unwrap();
    std::fs::write(
        &ext_trans_path,
        "---- MODULE ExtTrans ----\nEXTENDS HelperMod\nExtVal == HelperVal\n====\n",
    )
    .unwrap();
    std::fs::write(
        &root_path,
        "---- MODULE RootTrans ----\nEXTENDS ExtTrans\nVARIABLE x\nInit == x = ExtVal\nNext == x' = x\n====\n",
    )
    .unwrap();

    let stage = dir.join("stage");
    std::fs::create_dir_all(&stage).unwrap();
    std::fs::copy(&root_path, stage.join("RootTrans.tla")).unwrap();
    std::fs::copy(&ext_trans_path, stage.join("ExtTrans.tla")).unwrap();
    let spec = load_module_graph(&stage, "RootTrans", &["ExtTrans"]).expect("compile root");
    let intern = InternTable::default();

    // Missing helper without extra_modules fails with SemaError.
    let err = eval_extern_module(&ext_trans_path, &spec, &intern)
        .expect_err("missing HelperMod without module paths");
    assert!(
        err.message
            .contains("Cannot find source file for module HelperMod")
    );

    // With extra_modules (HelperMod explicit, HelperSub sibling of HelperMod in dir_c): succeeds.
    let defs = crate::eval_extern_module_with_modules(
        &ext_trans_path,
        &[helper_mod_path.clone(), ext_trans_path.clone()],
        &dir_a,
        &spec,
        &intern,
    )
    .expect("transitive user EXTENDS in extern module must succeed");
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].0, "ExtVal");

    // Direct transitive reference from root_spec to HelperVal also resolves.
    let root_direct = dir_a.join("RootDirect.tla");
    std::fs::write(
        &root_direct,
        "---- MODULE RootDirect ----\nEXTENDS ExtTrans\nVARIABLE x\nInit == x = HelperVal\nNext == x' = x\n====\n",
    )
    .unwrap();
    std::fs::copy(&root_direct, stage.join("RootDirect.tla")).unwrap();
    let spec_direct =
        load_module_graph(&stage, "RootDirect", &["ExtTrans"]).expect("compile root direct");
    let defs_direct = crate::eval_extern_module_with_modules(
        &ext_trans_path,
        &[helper_mod_path],
        &dir_a,
        &spec_direct,
        &intern,
    )
    .expect("direct ref to transitive extern symbol");
    assert!(defs_direct.iter().any(|(n, _)| n == "HelperVal"));

    // Cyclic EXTENDS in extern module fails cleanly instead of overflowing stack.
    let cyc_a = dir_c.join("CycA.tla");
    let cyc_b = dir_c.join("CycB.tla");
    std::fs::write(
        &cyc_a,
        "---- MODULE CycA ----\nEXTENDS CycB\nA == 1\n====\n",
    )
    .unwrap();
    std::fs::write(
        &cyc_b,
        "---- MODULE CycB ----\nEXTENDS CycA\nB == 2\n====\n",
    )
    .unwrap();
    let cyc_err = crate::eval_extern_module_with_modules(&cyc_a, &[cyc_b], &dir_a, &spec, &intern)
        .expect_err("cyclic extern EXTENDS must error");
    assert!(cyc_err.message.contains("Circular module dependency"));

    let _ = std::fs::remove_dir_all(&dir);
}
