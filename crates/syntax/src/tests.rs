use std::path::PathBuf;

use eistla_ir::{CfgValue, ConstBinding, ModuleId};

use crate::ast::{BinOpAst, Expr, ModuleItem, UnaryOpAst};
use crate::{lex_tla, parse_cfg, parse_module};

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

#[test]
fn all_examples_tla_files_parse() {
    let spec_files = [
        "examples/DieHard.tla",
        "examples/TwoPhase.tla",
        "examples/ConsensusTypes.tla",
        "examples/ConsensusBase.tla",
        "examples/Consensus.tla",
        "examples/MCConsensus.tla",
        "examples/StorageMini.tla",
        "examples/MCStorageMini.tla",
    ];
    for (idx, rel) in spec_files.iter().enumerate() {
        let path = data_file(rel);
        let src = std::fs::read_to_string(&path).expect("read spec file");
        let mod_id = ModuleId(u16::try_from(idx).expect("mod idx"));
        let parsed = parse_module(&src, mod_id).unwrap_or_else(|e| {
            panic!("Failed to parse {rel}: {e}");
        });
        assert!(!parsed.items.is_empty(), "{rel} has items");
    }
}

#[test]
fn lexer_tracks_1_indexed_spans_and_nested_comments() {
    let src = "\
---- MODULE SpanTest ----
(* outer (* nested *) comment *)
\\* line comment
Op == \"a\\n\\t\\\"\\\\\"
====";
    let tokens = lex_tla(src, ModuleId(0)).expect("lex ok");
    let kinds: Vec<crate::TokenKind> = tokens.iter().map(|t| t.kind.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            crate::TokenKind::DashDivider,
            crate::TokenKind::Module,
            crate::TokenKind::Ident("SpanTest".to_owned()),
            crate::TokenKind::DashDivider,
            crate::TokenKind::Ident("Op".to_owned()),
            crate::TokenKind::EqEq,
            crate::TokenKind::Str("a\n\t\"\\".to_owned()),
            crate::TokenKind::ModuleEnd,
            crate::TokenKind::Eof,
        ]
    );
    assert_eq!(tokens[0].span.start_line, 1);
    assert_eq!(tokens[0].span.start_col, 1);
    let op_tok = tokens
        .iter()
        .find(|t| matches!(&t.kind, crate::TokenKind::Ident(s) if s == "Op"))
        .expect("Op token");
    assert_eq!(op_tok.span.start_line, 4);
    assert_eq!(op_tok.span.start_col, 1);
    assert_eq!(op_tok.span.end_col, 2);
}

#[test]
fn precedence_arithmetic_tighter_than_range() {
    let src = "\
---- MODULE Prec ----
CONSTANT g, n
Range == g + 1 .. g + n
====";
    let m = parse_module(src, ModuleId(0)).expect("parse ok");
    let ModuleItem::OpDef(def) = &m.items[1] else {
        panic!("expected opdef");
    };
    let Expr::BinOp {
        op: BinOpAst::Range,
        lhs,
        rhs,
        ..
    } = &def.body
    else {
        panic!("expected range, got {:?}", def.body);
    };
    assert!(matches!(
        lhs.as_ref(),
        Expr::BinOp {
            op: BinOpAst::Add,
            ..
        }
    ));
    assert!(matches!(
        rhs.as_ref(),
        Expr::BinOp {
            op: BinOpAst::Add,
            ..
        }
    ));
}

#[test]
fn junction_indentation_strict_rules() {
    // Valid nested junction list.
    let ok = "\
---- MODULE JuncOk ----
Op(a, b, c) ==
    /\\ a = 1
    /\\ \\/ b = 2
       \\/ c = 3
====";
    assert!(parse_module(ok, ModuleId(0)).is_ok());

    // Valid: misaligned infix `/\` stays inside `\E` scope.
    let trace_junc = "\
---- MODULE JuncTrace ----
Op(msgs, e) ==
    CASE e.action = \"SentAck\" ->
            \\E a \\in msgs : /\\ a.type = \"AER\"
                           /\\ a.term = e.term
                           /\\ a.from = e.r
      [] OTHER -> FALSE
====";
    let tj = parse_module(trace_junc, ModuleId(0)).expect("trace junction parses");
    if let ModuleItem::OpDef(def) = &tj.items[0]
        && let Expr::Case { arms, .. } = &def.body
        && let Expr::Exists { body, .. } = &arms[0].1
    {
        assert!(matches!(
            body.as_ref(),
            Expr::BinOp {
                op: BinOpAst::And,
                ..
            }
        ));
    } else {
        panic!("expected CASE -> Exists(BinOp(And, ...))");
    }

    // Invalid: LET IN aligned at/left of bullet column inside junction.
    let bad_let_fence = "\
---- MODULE JuncBad1 ----
Op ==
    /\\ LET x == 1
    IN x = 1
====";
    assert!(parse_module(bad_let_fence, ModuleId(0)).is_err());

    // Invalid: non-bullet item aligned at bullet col.
    let bad_non_bullet = "\
---- MODULE JuncBadNonBullet ----
Op ==
    /\\ 1 = 1
    2 = 2
====";
    assert!(parse_module(bad_non_bullet, ModuleId(0)).is_err());

    // Invalid: continuation token not indented past bullet column.
    let bad_cont = "\
---- MODULE JuncBad2 ----
Op ==
    /\\ 1 =
    2
====";
    assert!(parse_module(bad_cont, ModuleId(0)).is_err());
}

#[test]
fn prime_on_arbitrary_exprs_and_lambda_and_let_params() {
    let src = "\
---- MODULE Complex ----
EXTENDS Sequences
LOCAL Helper(F(_, _), x) == F(x, x)
Op(l, spent, xs) ==
    LET Rec(a) == a + 1
    IN  /\\ Calm(l)'
        /\\ spent'.holds = 1
        /\\ SelectSeq(xs, LAMBDA e : e > 0) # <<>>
        /\\ \\E <<s, j>> \\in xs : s = Rec(j)
====";
    let m = parse_module(src, ModuleId(0)).expect("parse complex ok");
    assert_eq!(m.items.len(), 2);

    let full = "\
---- MODULE SyntaxFeatures ----
EXTENDS Naturals
CONSTANT Max
VARIABLE n, r
ASSUME Pos == Max > 0
RECURSIVE Fact(_)
Fact(k) == IF k <= 1 THEN 1 ELSE k * Fact(k - 1)
C == INSTANCE Counter WITH Max <- Max
Upd == [r EXCEPT ![1] = @ + 1, !.field = @ * 2]
Next == UNCHANGED <<n, r>> /\\ ENABLED (n' = n + 1)
Spec == C!Init /\\ [][Next]_n /\\ WF_n(Next) /\\ SF_n(Next)
====";
    let parsed = parse_module(full, ModuleId(0)).expect("full features parse");
    assert!(matches!(parsed.items[2], ModuleItem::Assume(_)));
    assert!(matches!(parsed.items[3], ModuleItem::Recursive(_, _)));
    assert!(matches!(parsed.items[5], ModuleItem::Instance(_)));
}

#[test]
fn broken_module_fails() {
    let broken = "\
------------------------------- MODULE Broken -------------------------------
VARIABLE n
Init == n =
Spec == Init /\\ [][UNCHANGED n]_n
=============================================================================";
    assert!(parse_module(broken, ModuleId(0)).is_err());
}

#[test]
fn cfg_parser_supports_all_directives_and_nested_comments() {
    let cfg_text = "\
\\* Top comment
(* outer (* nested *) comment
   INIT FakeInit *)
SPECIFICATION FairSpec
CONSTANTS
    Max = 5
    Nil = Nil
    Flag = TRUE
    Tag = \"ok\\n\"
    Pair = <<1, 2>>
    Rec = [a |-> 1, b |-> {r1, r2}]
    GenesisBase <- RootBase
INVARIANTS TypeOK NonNegative
PROPERTIES StepsByOneOrWraps EventuallyMax
SYMMETRY Sym
CONSTRAINTS BoundC
ACTION_CONSTRAINTS ActC
VIEW ViewOp
CHECK_DEADLOCK FALSE
ALIAS AliasOp
POSTCONDITION PostOp
";
    let cfg = parse_cfg(cfg_text).expect("cfg parse ok");
    assert_eq!(cfg.specification.as_deref(), Some("FairSpec"));
    assert_eq!(cfg.invariants, vec!["TypeOK", "NonNegative"]);
    assert_eq!(cfg.properties, vec!["StepsByOneOrWraps", "EventuallyMax"]);
    assert_eq!(cfg.symmetry.as_deref(), Some("Sym"));
    assert_eq!(cfg.constraints, vec!["BoundC"]);
    assert_eq!(cfg.action_constraints, vec!["ActC"]);
    assert_eq!(cfg.view.as_deref(), Some("ViewOp"));
    assert_eq!(cfg.check_deadlock, Some(false));
    assert_eq!(cfg.alias.as_deref(), Some("AliasOp"));
    assert_eq!(cfg.postcondition.as_deref(), Some("PostOp"));
    assert_eq!(cfg.constants.len(), 7);
    assert!(matches!(
        &cfg.constants[4],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Tuple(items),
            ..
        } if lhs == "Pair" && items == &vec![CfgValue::Int(1), CfgValue::Int(2)]
    ));
    assert!(matches!(
        &cfg.constants[6],
        ConstBinding::Substitute { lhs, rhs, .. } if lhs == "GenesisBase" && rhs == "RootBase"
    ));
}

#[test]
fn cfg_parser_rejects_malformed_inputs() {
    assert!(parse_cfg("CONSTANT Max =").is_err());
    assert!(parse_cfg("CONSTANT N = -3").is_err());
    assert!(parse_cfg("INIT").is_err());
    assert!(parse_cfg("CHECK_DEADLOCK MAYBE").is_err());
    assert!(parse_cfg("UNKNOWN_DIRECTIVE Foo").is_err());
    assert!(parse_cfg("CONSTANT S = {1, 2").is_err());
    assert!(parse_cfg("(* unterminated").is_err());
    assert!(parse_cfg("INIT A\nINIT B").is_err());
}

#[test]
fn mixed_unparenthesized_junctions_rejected_like_sany() {
    let bad_infix = "\
---- MODULE MixedInfix ----
VARIABLE x
Op == x = 1 \\/ x = 2 /\\ x = 3
====";
    assert!(parse_module(bad_infix, ModuleId(0)).is_err());

    let bad_infix_rev = "\
---- MODULE MixedInfixRev ----
VARIABLE x
Op == x = 1 /\\ x = 2 \\/ x = 3
====";
    assert!(parse_module(bad_infix_rev, ModuleId(0)).is_err());

    let bad_same_col = "\
---- MODULE MixedSameCol ----
VARIABLE x
Op ==
    /\\ x = 1
    \\/ x = 2
    /\\ x = 3
====";
    assert!(parse_module(bad_same_col, ModuleId(0)).is_err());

    let good = "\
---- MODULE MixedOk ----
VARIABLE x
OkParen == x = 1 \\/ (x = 2 /\\ x = 3)
OkImplies == x = 1 \\/ x = 2 => x = 3 /\\ x = 4
OkIffChain == x = 1 /\\ x = 2 <=> x = 3 => x = 4 \\/ x = 5
OkBulletThenOr ==
    /\\ x = 1
    \\/ x = 2
OkBulletThenOrChain ==
    /\\ x = 1
    \\/ x = 2
    \\/ x = 3
OkNestedBullet ==
    /\\ x = 1 \\/ x = 2
    /\\ x = 3
====";
    assert!(parse_module(good, ModuleId(0)).is_ok());

    let bad_mixed_eq = "\
---- MODULE MixedEq ----
VARIABLE x
Bad == x = 1 /\\ x = 2 = x = 3 \\/ x = 4
====";
    assert!(parse_module(bad_mixed_eq, ModuleId(0)).is_err());
}

#[test]
fn nonassoc_infix_and_temporal_prefix_precedence_match_sany() {
    for bad_expr in [
        "FALSE => FALSE => FALSE",
        "TRUE <=> TRUE <=> TRUE",
        "TRUE = TRUE = TRUE",
        "[] x = TRUE",
        "ENABLED x' = TRUE",
        "2 ^ 3 ^ 2",
        "1 .. 2 .. 3",
        "{1, 2} \\ {1} \\ {2}",
        "1 :> 2 :> 3",
        "SUBSET {1} \\X {2}",
        "SUBSET {1} + 2",
        "DOMAIN f + 2",
        "DOMAIN f \\X {2}",
        "UNION S \\X {2}",
        "<>x = 1",
        "UNCHANGED x = 1",
        "[]x'",
        "<>x'",
        "ENABLED x'",
        "UNCHANGED x'",
        "{1, 2} \\ {1} \\cup {3}",
        "{1} \\cup {2} \\ {1}",
        "{1} \\cup {2} \\cap {3}",
        "1 * 2 \\div 3",
        "1 \\div 2 * 3",
        "1 \\div 2 \\div 3",
        "1 + 2 % 3",
        "1 - 2 % 3",
        "1 % 2 + 3",
        "1 % 2 % 3",
        "2 * -3",
        "2 \\div -x",
        "2 ^ -1",
        "LET IN 1",
    ] {
        let src = format!("---- MODULE BadPrec ----\nVARIABLE x\nBad == {bad_expr}\n====");
        assert!(
            parse_module(&src, ModuleId(0)).is_err(),
            "expected SANY parse error for: {bad_expr}"
        );
    }
}

#[test]
fn sany_precedence_extends_and_ast_shape_parity() {
    for bad_mod in [
        "---- MODULE PostExtends ----\nVARIABLE x\nEXTENDS Naturals\nInit == x = 0\n====",
        "---- MODULE DupExtends ----\nEXTENDS Naturals\nEXTENDS Sequences\nInit == 1 = 1\n====",
        "---- MODULE DupExtendsDash ----\nEXTENDS Naturals\n----\nEXTENDS Sequences\nInit == 1 = 1\n====",
    ] {
        assert!(
            parse_module(bad_mod, ModuleId(0)).is_err(),
            "expected EXTENDS parse error for:\n{bad_mod}"
        );
    }

    let ok_src = "\
---- MODULE OkPrec ----
VARIABLE x
A == x' = x
P == x = 0
OkImpliesParen == (FALSE => FALSE) => FALSE
OkTemporalParen == ([] x) = TRUE
OkTemporalPrimeParen == [](x')
OkTemporalConj == [] x /\\ y
OkTemporalDot == []x.f
OkNotEnabled == ~ENABLED A
OkUnchangedField == UNCHANGED x.f
OkBoxDiamond == []<>P
OkAddNeg == 2 + -3
OkAddSub == 1 + 2 - 3 + 4
OkMulChain == 1 * 2 * 3
OkMulMod == 1 * 2 % 3
OkNegMod == -1 % 2
OkUnionChain == {1} \\cup {2} \\cup {3}
OkCapChain == {1} \\cap {2} \\cap {3}
OkSubsetRange == SUBSET 1..2
OkDomainRange == DOMAIN 1..2
OkUnionRange == UNION 1..2
OkSubsetPow == SUBSET 2 ^ 3
OkSubsetCrossParen == (SUBSET {1}) \\X {2}
OkBoxNeg == []-x
OkDiamondNeg == <>-x
OkEnabledNeg == ENABLED -x
OkUnchangedNeg == UNCHANGED -x
OkSubsetNeg == SUBSET -x
OkUnionNeg == UNION -x
OkDomainNeg == DOMAIN -x
OkAddVarNeg == 1 + -x
OkModNeg == 2 % -x
OkNotNeg == ~-x
OkNegPow == -2 ^ 2
====";
    let ok_mod = parse_module(ok_src, ModuleId(0)).expect("valid forms must parse cleanly");
    let find_body = |name: &str| {
        ok_mod
            .items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(def) if def.name == name => Some(&def.body),
                _ => None,
            })
            .unwrap()
    };
    assert!(matches!(
        find_body("OkSubsetRange"),
        Expr::BinOp {
            op: BinOpAst::Range,
            lhs,
            ..
        } if matches!(lhs.as_ref(), Expr::Unary { op: UnaryOpAst::Subset, .. })
    ));
    assert!(matches!(
        find_body("OkSubsetPow"),
        Expr::Unary {
            op: UnaryOpAst::Subset,
            expr,
            ..
        } if matches!(expr.as_ref(), Expr::BinOp { op: BinOpAst::Pow, .. })
    ));
    assert!(matches!(
        find_body("OkMulMod"),
        Expr::BinOp {
            op: BinOpAst::Mod,
            lhs,
            ..
        } if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::Mul, .. })
    ));
}

#[test]
fn infix_and_unary_operators_parse_as_call_arguments() {
    let src = "\
---- MODULE OpArgs ----
EXTENDS Integers, Sequences, TLC
Apply2(F(_,_), a, b) == F(a, b)
Apply1(F(_), a) == F(a)
OkSortLt == SortSeq(<<2, 1>>, <)
OkSortGt == SortSeq(<<1, 2>>, >)
OkAdd == Apply2(+, 2, 3)
OkSub == Apply2(-, 5, 2)
OkConcat == Apply2(\\o, <<1>>, <<2>>)
OkSelectNot == SelectSeq(<<TRUE, FALSE>>, ~)
OkNegArg == Apply2(+, -1, 2)
OkAndOpArg == Apply2(/\\, x, y)
OkAndExprArg == Apply1(/\\ a /\\ b, c)
====";
    let m = parse_module(src, ModuleId(0)).expect("operator arguments must parse cleanly");
    let find_body = |name: &str| {
        m.items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(def) if def.name == name => Some(&def.body),
                _ => None,
            })
            .unwrap()
    };

    assert!(matches!(
        find_body("OkSortLt"),
        Expr::Call { args, .. }
            if matches!(&args[1], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Lt, .. }))
    ));
    assert!(matches!(
        find_body("OkSortGt"),
        Expr::Call { args, .. }
            if matches!(&args[1], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Gt, .. }))
    ));
    assert!(matches!(
        find_body("OkAdd"),
        Expr::Call { args, .. }
            if matches!(&args[0], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Add, .. }))
    ));
    assert!(matches!(
        find_body("OkSub"),
        Expr::Call { args, .. }
            if matches!(&args[0], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Sub, .. }))
    ));
    assert!(matches!(
        find_body("OkConcat"),
        Expr::Call { args, .. }
            if matches!(&args[0], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Concat, .. }))
    ));
    assert!(matches!(
        find_body("OkSelectNot"),
        Expr::Call { args, .. }
            if matches!(&args[1], Expr::Lambda { params, body, .. }
                if params.len() == 1 && matches!(body.as_ref(), Expr::Unary { op: UnaryOpAst::Not, .. }))
    ));
    assert!(matches!(
        find_body("OkNegArg"),
        Expr::Call { args, .. }
            if matches!(&args[1], Expr::Unary { op: UnaryOpAst::Neg, .. })
    ));
    assert!(matches!(
        find_body("OkAndOpArg"),
        Expr::Call { args, .. }
            if matches!(&args[0], Expr::Lambda { params, body, .. }
                if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::And, .. }))
    ));
    assert!(matches!(
        find_body("OkAndExprArg"),
        Expr::Call { args, .. }
            if matches!(
                &args[0],
                Expr::Junction { is_or: false, items, .. }
                    if matches!(&items[0], Expr::BinOp { op: BinOpAst::And, .. })
            )
    ));
}

#[test]
fn round10_unary_neg_dot_const_infix_and_instance_with_operators() {
    let src = "\
---- MODULE OpWith ----
CONSTANT _ + _, A
Add(x, y) == x + y
M1 == INSTANCE Sub WITH F <- +, + <- Add, G <- -.
M2 == INSTANCE Sub WITH a <- -1, b <- -Add(1, 2), F <- SUBSET {1, 2}
M3 == INSTANCE Sub WITH F <- -
M4 == INSTANCE Sub WITH P <- /\\ A = 1 /\\ A = 2, Q <- /\\
CallNegDot == App1(-., 5)
====";
    let m = parse_module(src, ModuleId(0)).expect("parse ok");
    let ModuleItem::Constants(consts, _) = &m.items[0] else {
        panic!("expected CONSTANTS");
    };
    assert_eq!(consts.len(), 2);
    assert_eq!(consts[0].name, "+");
    assert_eq!(consts[0].arity, 2);
    assert_eq!(consts[1].name, "A");
    assert_eq!(consts[1].arity, 0);

    let find_inst = |alias: &str| {
        m.items
            .iter()
            .find_map(|it| match it {
                ModuleItem::Instance(inst) if inst.alias.as_deref() == Some(alias) => Some(inst),
                _ => None,
            })
            .unwrap()
    };
    let m1 = find_inst("M1");
    assert_eq!(m1.substitutions[0].0, "F");
    assert!(matches!(
        &m1.substitutions[0].1,
        Expr::Lambda { params, body, .. }
            if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Add, .. })
    ));
    assert_eq!(m1.substitutions[1].0, "+");
    assert!(matches!(&m1.substitutions[1].1, Expr::Ident(s, _) if s == "Add"));
    assert_eq!(m1.substitutions[2].0, "G");
    assert!(matches!(
        &m1.substitutions[2].1,
        Expr::Lambda { params, body, .. }
            if params.len() == 1 && matches!(body.as_ref(), Expr::Unary { op: UnaryOpAst::Neg, .. })
    ));

    let m2 = find_inst("M2");
    assert!(matches!(
        &m2.substitutions[0].1,
        Expr::Unary {
            op: UnaryOpAst::Neg,
            ..
        }
    ));
    assert!(matches!(
        &m2.substitutions[1].1,
        Expr::Unary {
            op: UnaryOpAst::Neg,
            ..
        }
    ));
    assert!(matches!(
        &m2.substitutions[2].1,
        Expr::Unary {
            op: UnaryOpAst::Subset,
            ..
        }
    ));

    let m3 = find_inst("M3");
    assert!(matches!(
        &m3.substitutions[0].1,
        Expr::Lambda { params, body, .. }
            if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::Sub, .. })
    ));

    let m4 = find_inst("M4");
    assert!(matches!(
        &m4.substitutions[0].1,
        Expr::Junction { is_or: false, .. }
    ));
    assert!(matches!(
        &m4.substitutions[1].1,
        Expr::Lambda { params, body, .. }
            if params.len() == 2 && matches!(body.as_ref(), Expr::BinOp { op: BinOpAst::And, .. })
    ));

    let call = m
        .items
        .iter()
        .find_map(|it| match it {
            ModuleItem::OpDef(d) if d.name == "CallNegDot" => Some(&d.body),
            _ => None,
        })
        .unwrap();
    assert!(matches!(
        call,
        Expr::Call { args, .. }
            if matches!(&args[0], Expr::Lambda { params, body, .. }
                if params.len() == 1 && matches!(body.as_ref(), Expr::Unary { op: UnaryOpAst::Neg, .. }))
    ));
}

#[test]
fn round11_digit_idents_double_minus_and_user_vs_builtin_infix_ops() {
    use crate::lex_tla;
    let id_mod = "\
---- MODULE IdDigit ----
1a == 1
0_foo == 2
Ok == (1 - -1) = 2 /\\ 1a + 0_foo = 3
====";
    let parsed_id = parse_module(id_mod, ModuleId(0)).expect("digit-prefixed idents must parse");
    assert!(matches!(
        &parsed_id.items[0],
        ModuleItem::OpDef(d) if d.name == "1a"
    ));
    assert!(matches!(
        &parsed_id.items[1],
        ModuleItem::OpDef(d) if d.name == "0_foo"
    ));

    assert!(lex_tla("---- MODULE Bad12 ----\n1_2 == 1\n====", ModuleId(0)).is_err());
    assert!(
        parse_module(
            "---- MODULE BadDashDash ----\nASSUME --1 = 1\n====",
            ModuleId(0)
        )
        .is_err()
    );

    let user_mod = "\
---- MODULE UserOp ----
CONSTANT _ \\oplus _, _ \\prec _
Add(a, b) == a + b
M == INSTANCE Sub WITH \\oplus <- Add, F <- \\oplus, G <- \\prec
Use(a, b, c) == (a \\oplus b) \\prec c
====";
    let parsed_user = parse_module(user_mod, ModuleId(0)).expect("user infix ops must parse");
    let ModuleItem::Constants(consts, _) = &parsed_user.items[0] else {
        panic!("expected CONSTANTS");
    };
    assert_eq!(consts[0].name, "\\oplus");
    assert_eq!(consts[1].name, "\\prec");

    for bad_const in [
        "---- MODULE BadConstCross ----\nCONSTANT _ \\X _\n====",
        "---- MODULE BadConstAnd ----\nCONSTANT _ /\\ _\n====",
    ] {
        assert!(
            parse_module(bad_const, ModuleId(0)).is_err(),
            "builtin constant decl must fail parse: {bad_const}"
        );
    }
    assert!(
        parse_module(
            "---- MODULE BadWithCross ----\nM == INSTANCE Sub WITH \\X <- Add\n====",
            ModuleId(0)
        )
        .is_err()
    );
}

#[test]
fn round12_user_infix_defs_new_ops_and_cfg_section_keyword_m2() {
    let ops_src = "\
---- MODULE R12Infix ----
EXTENDS Naturals
RECURSIVE _ ++ _
a ++ b == IF b = 0 THEN a ELSE (a + 1) ++ (b - 1)
a \\subset b == a < b
a \\supset b == a > b
a \\supseteq b == a >= b
a \\bigcirc b == a * 10 + b
a / b == a + b
a |- b == a + b
a |= b == a + b
a -| b == a + b
a =| b == a + b
a ::= b == a + b
a := b == a + b
a ... b == a + b
a !! b == a + b
a ?? b == a + b
a ## b == a + b
a $$ b == a + b
a <: b == a + b
a | b == a + b
a & b == a + b
a $ b == a + b
M == INSTANCE Sub WITH F <- -
a -- b == a - b
PrecTight == 1 + 2 / 3
PrecRel == 1 + 2 |- 3
AssocLeft == 1 & 2 & 3
AssocCircle == 1 \\bigcirc 2 \\bigcirc 3
LetDef == LET a ** b == a * b IN 2 ** 3
====";
    let m = parse_module(ops_src, ModuleId(0)).expect("round12 infix defs and ops must parse");
    let find_body = |name: &str| {
        m.items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(d) if d.name == name => Some(&d.body),
                _ => None,
            })
            .unwrap()
    };
    assert!(matches!(
        find_body("PrecTight"),
        Expr::BinOp {
            op: BinOpAst::Add,
            rhs,
            ..
        } if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("/"), .. })
    ));
    assert!(matches!(
        find_body("PrecRel"),
        Expr::BinOp {
            op: BinOpAst::UserInfix("|-"),
            lhs,
            ..
        } if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::Add, .. })
    ));
    assert!(matches!(
        find_body("AssocLeft"),
        Expr::BinOp {
            op: BinOpAst::UserInfix("&"),
            lhs,
            ..
        } if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("&"), .. })
    ));
    assert!(matches!(
        find_body("AssocCircle"),
        Expr::BinOp {
            op: BinOpAst::UserInfix("\\bigcirc"),
            lhs,
            ..
        } if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("\\bigcirc"), .. })
    ));

    for non_assoc in [
        "---- MODULE NonAssocSlash ----\nA == 1 / 2 / 3\n====",
        "---- MODULE NonAssocBangBang ----\nA == 1 !! 2 !! 3\n====",
        "---- MODULE NonAssocDots ----\nA == 1 ... 2 ... 3\n====",
    ] {
        assert!(
            parse_module(non_assoc, ModuleId(0)).is_err(),
            "non-assoc op must reject chaining: {non_assoc}"
        );
    }
}

#[test]
fn round12_cfg_section_keyword_kills_m2() {
    // Kills M2 in cfg.rs:514 (section keyword where a CONSTANT value is expected).
    for kw in ["INVARIANT", "INIT", "NEXT", "PROPERTY", "SPECIFICATION"] {
        let cfg = format!("CONSTANT C =\n{kw} X\n");
        let err = parse_cfg(&cfg).expect_err(&format!("missing value before {kw} must error"));
        assert!(
            err.message
                .contains(&format!("Missing value before '{kw}'")),
            "unexpected error for {kw}: {}",
            err.message
        );
    }
}

#[test]
fn round13_bp_add_conflicts_and_reject_with_cross_m5() {
    for bad in [
        "---- MODULE M ----\na \\oplus b == a\nA == 1 + 2 \\oplus 3\n====",
        "---- MODULE M ----\na ++ b == a\nA == 1 + 2 ++ 3\n====",
        "---- MODULE M ----\na \\oplus b == a\na ++ b == a\nA == 1 \\oplus 2 ++ 3\n====",
        "---- MODULE M ----\na \\ominus b == a\nA == 1 - 2 \\ominus 3\n====",
        "---- MODULE M ----\na -- b == a\nA == 1 - 2 -- 3\n====",
        "---- MODULE M ----\nA == 1 % 2 + 3\n====",
        "---- MODULE M ----\nA == 5 % 3 % 2\n====",
        "---- MODULE M ----\na | b == a\nA == 1 | 2 + 3\n====",
        "---- MODULE M ----\nS == INSTANCE Sub WITH F <- \\X\n====",
        "---- MODULE M ----\nApply(F(_,_), x, y) == F(x, y)\nA == Apply(\\X, {1}, {2})\n====",
    ] {
        assert!(
            parse_module(bad, ModuleId(0)).is_err(),
            "expected parse error for: {bad}"
        );
    }

    for good in [
        "---- MODULE M ----\nA == 1 + 2 - 3 + 4\n====",
        "---- MODULE M ----\na \\oplus b == a\nA == 1 \\oplus 2 \\oplus 3\n====",
        "---- MODULE M ----\na \\ominus b == a\nA == 1 \\ominus 2 \\ominus 3\n====",
        "---- MODULE M ----\na \\oplus b == a\na \\ominus b == a\nA == 1 \\oplus 2 \\ominus 3\n====",
        "---- MODULE M ----\na \\ominus b == a\nA == 1 + 2 \\ominus 3\n====",
        "---- MODULE M ----\na \\oplus b == a\nA == 1 - 2 \\oplus 3\n====",
        "---- MODULE M ----\na ++ b == a\na -- b == a\nA == 1 ++ 2 -- 3\n====",
        "---- MODULE M ----\na | b == a\nA == 1 | 2 | 3\n====",
    ] {
        assert!(
            parse_module(good, ModuleId(0)).is_ok(),
            "expected parse ok for: {good}"
        );
    }
}

#[test]
fn round14_underscore_idents_and_prefix_infix_calls() {
    for bad in [
        "---- MODULE M ----\n__ == 1\n====",
        "---- MODULE M ----\n_1 == 1\n====",
        "---- MODULE M ----\n_0_ == 1\n====",
        "---- MODULE M ----\nA == -(5, 2)\n====",
        "---- MODULE M ----\nA == +(1)\n====",
        "---- MODULE M ----\nA == \\X({1}, {2})\n====",
    ] {
        assert!(
            parse_module(bad, ModuleId(0)).is_err(),
            "expected parse error for: {bad}"
        );
    }
    for good in [
        "---- MODULE M ----\nApply(F(_, _), a, b) == F(a, b)\n_x == 1\n_1a == 2\nA == +(1, 2)\nB == \\o(<<1>>, <<2>>)\nC == \\cup({1}, {2})\nD == :>(1, 2)[1]\n====",
        "---- MODULE M ----\na \\oplus b == a\nA == \\oplus(1, 2)\n====",
    ] {
        assert!(
            parse_module(good, ModuleId(0)).is_ok(),
            "expected parse ok for: {good}"
        );
    }
}

#[test]
fn round15_subscript_dot_with_prefix_infix_cfg_ms1_and_nested_junction() {
    // Kills MS1 (cfg.rs:391 `!is_section_keyword(name)` in `expect_name`).
    assert!(parse_cfg("INIT NEXT\n").is_err());
    assert!(parse_cfg("SPECIFICATION INVARIANT\n").is_err());
    assert!(parse_cfg("CONSTANT a <- PROPERTY\n").is_err());

    // parse_subscript_expr must not absorb `.field`: `[][FALSE]_r.a` parses as
    // `FieldAccess(BoxAction, "a")`, `WF_r.a(Next)` is rejected, while
    // `[][FALSE]_(r.a)` and `[][FALSE]_M!v` parse cleanly.
    let dot_src = "---- MODULE SubDot ----\nVARIABLE r\nP == [][FALSE]_r.a\n====";
    let dot_mod =
        parse_module(dot_src, ModuleId(0)).expect("field after _r parses outside BoxAction");
    let p_body = dot_mod
        .items
        .iter()
        .find_map(|item| match item {
            ModuleItem::OpDef(d) if d.name == "P" => Some(&d.body),
            _ => None,
        })
        .expect("P body");
    assert!(matches!(
        p_body,
        Expr::Unary {
            op: UnaryOpAst::Always,
            expr,
            ..
        } if matches!(
            expr.as_ref(),
            Expr::FieldAccess { record, field, .. }
                if field == "a" && matches!(record.as_ref(), Expr::BoxAction { .. })
        )
    ));
    assert!(
        parse_module(
            "---- MODULE WfDot ----\nVARIABLE r\nP == WF_r.a(TRUE)\n====",
            ModuleId(0)
        )
        .is_err()
    );
    assert!(
        parse_module(
            "---- MODULE ParenDot ----\nVARIABLE r\nP == [][FALSE]_(r.a)\nQ == [][FALSE]_M!v\n====",
            ModuleId(0)
        )
        .is_ok()
    );

    // parse_with_rhs handles prefix infix calls `WITH c <- +(1, 2)` while keeping `WITH + <- +`.
    let with_src = "\
---- MODULE WithPrefixInfix ----
EXTENDS Naturals
M == INSTANCE Sub WITH c <- +(1, 2), + <- +, s <- \\o(<<1>>, <<2>>)
====";
    let with_mod = parse_module(with_src, ModuleId(0)).expect("WITH prefix infix parses");
    let inst = with_mod
        .items
        .iter()
        .find_map(|item| match item {
            ModuleItem::Instance(i) => Some(i),
            _ => None,
        })
        .expect("instance");
    assert_eq!(inst.substitutions.len(), 3);
    assert!(matches!(
        inst.substitutions[0].1,
        Expr::BinOp {
            op: BinOpAst::Add,
            ..
        }
    ));
    assert!(matches!(
        inst.substitutions[1].1,
        Expr::Lambda { ref params, .. } if params.len() == 2
    ));

    // Nested same-operator indented junction lists.
    let nested_junc = "\
---- MODULE NestedJunc ----
P == /\\ /\\ 1 = 1
        /\\ 2 = 2
     /\\ 3 = 3
====
";
    let nj = parse_module(nested_junc, ModuleId(0)).expect("nested same-op junction parses");
    let nj_body = nj
        .items
        .iter()
        .find_map(|item| match item {
            ModuleItem::OpDef(d) if d.name == "P" => Some(&d.body),
            _ => None,
        })
        .expect("P");
    assert!(matches!(
        nj_body,
        Expr::Junction { is_or: false, items, .. }
            if items.len() == 2
                && matches!(&items[0], Expr::Junction { is_or: false, items: inner, .. } if inner.len() == 2)
    ));
}

#[test]
fn round16_subscript_qualified_and_param_mod_calls() {
    let src = "\
---- MODULE SubModCall ----
VARIABLE x, Next
Q == [][FALSE]_M!v
R == [][Next]_M(1)!w
S == [][Next]_M(1)!N(2)!w
T == WF_M(1)!w(Next)
U == WF_x(Next)
V == [][Next]_Op(1)
====";
    let m = parse_module(src, ModuleId(0)).expect("subscript variants parse");
    let body_of = |name: &str| {
        m.items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(d) if d.name == name => Some(&d.body),
                _ => None,
            })
            .expect(name)
    };

    // Q: [][FALSE]_M!v (kills M2).
    assert!(matches!(
        body_of("Q"),
        Expr::Unary { op: UnaryOpAst::Always, expr, .. }
            if matches!(
                expr.as_ref(),
                Expr::BoxAction { vars, .. }
                    if matches!(vars.as_ref(), Expr::Qualified { module, name, .. }
                        if name == "v" && matches!(module.as_ref(), Expr::Ident(m_name, _) if m_name == "M"))
            )
    ));

    // R: [][Next]_M(1)!w.
    assert!(matches!(
        body_of("R"),
        Expr::Unary { op: UnaryOpAst::Always, expr, .. }
            if matches!(
                expr.as_ref(),
                Expr::BoxAction { vars, .. }
                    if matches!(vars.as_ref(), Expr::Qualified { module, name, .. }
                        if name == "w" && matches!(module.as_ref(), Expr::Call { callee, args, .. }
                            if args.len() == 1 && matches!(callee.as_ref(), Expr::Ident(m_name, _) if m_name == "M")))
            )
    ));

    // S: [][Next]_M(1)!N(2)!w.
    assert!(matches!(
        body_of("S"),
        Expr::Unary { op: UnaryOpAst::Always, expr, .. }
            if matches!(
                expr.as_ref(),
                Expr::BoxAction { vars, .. }
                    if matches!(vars.as_ref(), Expr::Qualified { module: outer_mod, name: outer_n, .. }
                        if outer_n == "w" && matches!(outer_mod.as_ref(), Expr::Call { callee: inner_q, args, .. }
                            if args.len() == 1 && matches!(inner_q.as_ref(), Expr::Qualified { module: base, name: mid_n, .. }
                                if mid_n == "N" && matches!(base.as_ref(), Expr::Call { args: b_args, .. } if b_args.len() == 1))))
            )
    ));

    // T: WF_M(1)!w(Next).
    assert!(matches!(
        body_of("T"),
        Expr::WeakFairness { vars, action, .. }
            if matches!(action.as_ref(), Expr::Ident(a_name, _) if a_name == "Next")
                && matches!(vars.as_ref(), Expr::Qualified { module, name, .. }
                    if name == "w" && matches!(module.as_ref(), Expr::Call { args, .. } if args.len() == 1))
    ));

    // U: WF_x(Next).
    assert!(matches!(
        body_of("U"),
        Expr::WeakFairness { vars, action, .. }
            if matches!(vars.as_ref(), Expr::Ident(v_name, _) if v_name == "x")
                && matches!(action.as_ref(), Expr::Ident(a_name, _) if a_name == "Next")
    ));

    // V: [][Next]_Op(1) parses `(1)` outside `BoxAction` (kills missing `!` guard).
    assert!(matches!(
        body_of("V"),
        Expr::Unary { op: UnaryOpAst::Always, expr, .. }
            if matches!(
                expr.as_ref(),
                Expr::Call { callee, args, .. }
                    if args.len() == 1 && matches!(
                        callee.as_ref(),
                        Expr::BoxAction { vars, .. } if matches!(vars.as_ref(), Expr::Ident(v_name, _) if v_name == "Op")
                    )
            )
    ));
}

#[test]
fn round17_fairness_op_call_subscripts() {
    let src = "\
---- MODULE FairOpCall ----
VARIABLE x, Next
A == WF_Op(1)(Next)
B == SF_Op(1)(Next)
C == WF_M!Op(1)(Next)
D == SF_M!Op(1)(Next)
E == WF_P(1)!N(2)!Op(3)(Next)
F == [][Next]_Op(1)(2)
G == <<Next>>_Op(1)(2)
H == WF_x(Next)
====";
    let m = parse_module(src, ModuleId(0)).expect("fairness op-call subscripts parse");
    let body_of = |name: &str| {
        m.items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(d) if d.name == name => Some(&d.body),
                _ => None,
            })
            .expect(name)
    };
    let is_call_ident = |e: &Expr, want: &str| {
        matches!(e, Expr::Call { callee, args, .. }
            if args.len() == 1 && matches!(callee.as_ref(), Expr::Ident(n, _) if n == want))
    };
    let is_call_qual = |e: &Expr, mod_name: &str, op_name: &str| {
        matches!(e, Expr::Call { callee, args, .. }
            if args.len() == 1 && matches!(callee.as_ref(), Expr::Qualified { module, name, .. }
                if name == op_name && matches!(module.as_ref(), Expr::Ident(mn, _) if mn == mod_name)))
    };

    assert!(
        matches!(body_of("A"), Expr::WeakFairness { vars, action, .. }
        if is_call_ident(vars, "Op") && matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next"))
    );
    assert!(
        matches!(body_of("B"), Expr::StrongFairness { vars, action, .. }
        if is_call_ident(vars, "Op") && matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next"))
    );
    assert!(
        matches!(body_of("C"), Expr::WeakFairness { vars, action, .. }
        if is_call_qual(vars, "M", "Op") && matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next"))
    );
    assert!(
        matches!(body_of("D"), Expr::StrongFairness { vars, action, .. }
        if is_call_qual(vars, "M", "Op") && matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next"))
    );
    assert!(
        matches!(body_of("E"), Expr::WeakFairness { vars, action, .. }
        if matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next")
            && matches!(vars.as_ref(), Expr::Call { callee, args, .. }
                if args.len() == 1 && matches!(callee.as_ref(), Expr::Qualified { module: n_call, name: op_n, .. }
                    if op_n == "Op" && matches!(n_call.as_ref(), Expr::Call { callee: n_qual, args: n_args, .. }
                        if n_args.len() == 1 && is_call_qual_mod(n_qual, "P", "N")))))
    );
    assert!(
        matches!(body_of("F"), Expr::Unary { op: UnaryOpAst::Always, expr, .. }
        if matches!(expr.as_ref(), Expr::Call { callee: inner, args: outer_args, .. }
            if outer_args.len() == 1 && matches!(inner.as_ref(), Expr::Call { callee: bx, args: inner_args, .. }
                if inner_args.len() == 1 && matches!(bx.as_ref(), Expr::BoxAction { vars, .. }
                    if matches!(vars.as_ref(), Expr::Ident(v, _) if v == "Op")))))
    );
    assert!(
        matches!(body_of("G"), Expr::Call { callee: inner, args: outer_args, .. }
        if outer_args.len() == 1 && matches!(inner.as_ref(), Expr::Call { callee: ang, args: inner_args, .. }
            if inner_args.len() == 1 && matches!(ang.as_ref(), Expr::AngleAction { vars, .. }
                if matches!(vars.as_ref(), Expr::Ident(v, _) if v == "Op"))))
    );
    assert!(
        matches!(body_of("H"), Expr::WeakFairness { vars, action, .. }
        if matches!(vars.as_ref(), Expr::Ident(v, _) if v == "x")
            && matches!(action.as_ref(), Expr::Ident(a, _) if a == "Next"))
    );
}

fn is_call_qual_mod(e: &Expr, mod_name: &str, op_name: &str) -> bool {
    matches!(e, Expr::Qualified { module, name, .. }
        if name == op_name && matches!(module.as_ref(), Expr::Call { callee, args, .. }
            if args.len() == 1 && matches!(callee.as_ref(), Expr::Ident(mn, _) if mn == mod_name)))
}

#[test]
fn round18_empty_param_and_call_arg_lists_rejected() {
    let empty_def = "---- MODULE EmptyDef ----\nOp0() == 1\n====";
    assert!(parse_module(empty_def, ModuleId(0)).is_err());

    let empty_call = "---- MODULE EmptyCall ----\nOp == F()\n====";
    assert!(parse_module(empty_call, ModuleId(0)).is_err());

    let empty_fair = "---- MODULE EmptyFair ----\nOp == WF_Op0()(Next)\n====";
    assert!(parse_module(empty_fair, ModuleId(0)).is_err());
}
