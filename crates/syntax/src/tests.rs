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
    assert!(parse_cfg("CONSTANT N = --1").is_err());
    assert!(parse_cfg("CONSTANT N = -TRUE").is_err());
    assert!(parse_cfg("CONSTANT N = 9223372036854775808").is_err());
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

#[test]
#[allow(clippy::too_many_lines)]
fn cfg_parser_supports_negative_ints_operators_qualified_and_type_directives() {
    let cfg_text = "\
CONSTANT
    Neg1 = -1
    NegSp = - 5
    MinInt = -9223372036854775808
    NegSet = {-1, 0, 1}
    NegTup = <<-1, -2>>
    NegRec = [a |-> -5]
    M!C = -7
    + <- MyPlus
    - <- MyMinus
    \\o <- MyConcat
    \\circ <- MyConcat2
    -. <- MyNeg
    \\leq <- MyLeq
    <= <- MyLeq2
    =< <- MyLeq3
    \\geq <- MyGeq
    >= <- MyGeq2
    \\oplus <- MyOplus
    (+) <- MyOplus2
    (-) <- MyOminus
    (.) <- MyOdot
    (/) <- MyOslash
    (\\X) <- MyOtimes
    ^* <- MyStar
    ^+ <- MyPlusPost
    ^# <- MyHash
    Len <- MyLen
    Cardinality <- MyCard
    F <- +
    G <- -.
    H <- \\o
    M!Op <- MyOp
    M ! SpacedOp <- MyOp2
    M!N!DeepOp <- OtherOp
    M!+ <- ModPlus
    Op <- [SubMod] Repl
TYPE TypeOK
TYPE_CONSTRAINT TypeConstr
TERMINAL TermPred
";
    let cfg = parse_cfg(cfg_text).expect("extended cfg must parse");
    assert_eq!(cfg.type_name.as_deref(), Some("TypeOK"));
    assert_eq!(cfg.type_constraint.as_deref(), Some("TypeConstr"));
    assert_eq!(cfg.terminal.as_deref(), Some("TermPred"));
    assert_eq!(cfg.constants.len(), 36);

    assert!(matches!(
        &cfg.constants[0],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Int(-1),
            ..
        } if lhs == "Neg1"
    ));
    assert!(matches!(
        &cfg.constants[1],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Int(-5),
            ..
        } if lhs == "NegSp"
    ));
    assert!(matches!(
        &cfg.constants[2],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Int(i64::MIN),
            ..
        } if lhs == "MinInt"
    ));
    assert!(matches!(
        &cfg.constants[3],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Set(items),
            ..
        } if lhs == "NegSet" && items == &vec![CfgValue::Int(-1), CfgValue::Int(0), CfgValue::Int(1)]
    ));
    assert!(matches!(
        &cfg.constants[4],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Tuple(items),
            ..
        } if lhs == "NegTup" && items == &vec![CfgValue::Int(-1), CfgValue::Int(-2)]
    ));
    assert!(matches!(
        &cfg.constants[5],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Record(fields),
            ..
        } if lhs == "NegRec" && fields == &vec![("a".to_owned(), CfgValue::Int(-5))]
    ));
    assert!(matches!(
        &cfg.constants[6],
        ConstBinding::Assign {
            lhs,
            value: CfgValue::Int(-7),
            ..
        } if lhs == "M!C"
    ));
    assert!(matches!(
        &cfg.constants[32],
        ConstBinding::Substitute { lhs, rhs, .. } if lhs == "M!SpacedOp" && rhs == "MyOp2"
    ));
    assert!(matches!(
        &cfg.constants[33],
        ConstBinding::Substitute { lhs, rhs, .. } if lhs == "M!N!DeepOp" && rhs == "OtherOp"
    ));
    assert!(matches!(
        &cfg.constants[34],
        ConstBinding::Substitute { lhs, rhs, .. } if lhs == "M!+" && rhs == "ModPlus"
    ));
    assert!(matches!(
        &cfg.constants[35],
        ConstBinding::ModSubstitute { lhs, module, rhs, .. }
            if lhs == "Op" && module == "SubMod" && rhs == "Repl"
    ));
}

#[test]
fn cfg_parser_rejects_invalid_negative_ops_qualified_and_type_directives() {
    for bad in [
        "CONSTANT N = -9223372036854775809",
        "CONSTANT N = - -1",
        "CONSTANT N = -",
        "CONSTANT N = -.1",
        "CONSTANTS A = 1, B = 2",
        "CONSTANT Op <- M!Repl",
        "CONSTANT Op <- [Mod] M!Repl",
        "CONSTANT = 1",
        "CONSTANT = = 1",
        "INIT M!Init",
        "INVARIANT M!Inv",
        "TYPE",
        "TYPE\nINIT Init",
        "TYPE A B",
        "TYPE A\nTYPE B",
        "TYPE_CONSTRAINT",
        "TYPE_CONSTRAINT A B",
        "TYPE_CONSTRAINT A\nTYPE_CONSTRAINT B",
        "TERMINAL",
        "TERMINAL A B",
        "TERMINAL A\nTERMINAL B",
    ] {
        assert!(parse_cfg(bad).is_err(), "expected parse error for:\n{bad}");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_2_module_framing_theorems_proofs_func_defs_and_let_instance() {
    // 1. Pre-module preamble (prose ?, PlusCal ;, CONFIG block) + post-==== trailing text + accurate spans + submodule + inner divider.
    let framed = "\
Some prose before module? Yes! PlusCal ; --- ===
---- CONFIG Foo ----
INIT Init
=====
---- MODULE FramedRoot ----
EXTENDS Naturals
CONSTANT N
----
f[x \\in 1..N] == x + 1
---- MODULE Inner ----
Helper(a) == a + N
====
LOCAL g[x \\in {1, 2}] == x * 2
Op == LET LOCAL M == INSTANCE Inner IN M!Helper(f[1]) + g[2]
====
Trailing text after module end with invalid tokens ? ; --- ===
---- MODULE SecondModule ----
X == 1
====
";
    let m = parse_module(framed, ModuleId(0)).expect("framed module must parse");
    assert_eq!(m.name, "FramedRoot");
    assert_eq!(m.span.start_line, 5);
    assert!(
        m.items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(f) if f.name == "f"))
    );
    assert!(
        m.items
            .iter()
            .any(|it| matches!(it, ModuleItem::Submodule(sub) if sub.name == "Inner"))
    );
    assert!(
        m.items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(g) if g.name == "g" && g.is_local))
    );

    // 2. Reject <4 dashes/equals inside module or LOCAL submodule / LOCAL ASSUME / LOCAL THEOREM.
    for bad in [
        "--- MODULE TooFew ----\nA == 1\n====",
        "---- MODULE Unclosed ----\nA == 1\n===",
        "---- MODULE Trailing ---- junk\nA == 1\n====",
        "---- MODULE LocalSub ----\nLOCAL ---- MODULE S ----\nA == 1\n====\n====",
        "---- MODULE LocalAssume ----\nLOCAL ASSUME TRUE\n====",
        "---- MODULE LocalThm ----\nLOCAL THEOREM TRUE\n====",
        "---- MODULE BadStepStar ----\nTHEOREM TRUE\n<*>1. TRUE\n<1> QED\n====",
        "---- MODULE BadStepPlus ----\nTHEOREM TRUE\n<+>1. TRUE\n<1> QED\n====",
        "---- MODULE ConsecPlusTop ----\nTHEOREM 1 = 1\n<+>. 1 = 1\n<+>. QED\n====",
        "---- MODULE ConsecPlusSub ----\nTHEOREM 1 = 1\n<1>1. 1 = 1\n  <+>. 1 = 1\n  <+>. QED\n<1>2. QED\n====",
        "---- MODULE MissingQed ----\nTHEOREM 1 = 1\n<1>1. 1 = 1\n====",
        "---- MODULE SpacedNegDot ----\nI == INSTANCE Integers\nA == I!- .(5)\n====",
    ] {
        assert!(
            parse_module(bad, ModuleId(0)).is_err(),
            "must reject:\n{bad}"
        );
    }

    // 3. Theorems, AXIOM, LEMMA, COROLLARY, PROPOSITION, ASSUME/PROVE, step proofs, record fields, circled ops, LET INSTANCE WITH ... IN.
    let proofs_and_sugar = "\
---- MODULE ProofsAndSugar ----
EXTENDS Naturals
AXIOM Ax == TRUE
ASSUME Asm == 1 = 1
LEMMA Lem == ASSUME NEW CONSTANT x, lab :: x \\in Nat, NEW STATE s, NEW ACTION a, NEW TEMPORAL t PROVE x = x
  PROOF OBVIOUS
COROLLARY Cor == TRUE
  PROOF OMITTED
PROPOSITION Prop == TRUE
  PROOF BY ONLY Asm, Ax DEF Nat
THEOREM Thm == 1 + 1 = 2
  <1>a. DEFINE helper[n \\in 1..2] == n
        H(z) == z + 1
  <1>1. HAVE 1 = 1
  <1>2. TAKE y \\in {1, 2}
  <1>3. WITNESS 1
  <1>4. SUFFICES ASSUME TRUE PROVE TRUE
    <+>. PICK w \\in {1} : w = 1
      PROOF BY <1>1
    <*>. QED OBVIOUS
  <1> QED BY DEF helper, H
Fields(r) == r.WF_ \\cup r.SF_ \\cup r.PROOF \\cup r.NEW \\cup [r EXCEPT !.BY = 1, !.OBVIOUS = 2]
Circled(a, b) == (a (+) b) = (a (-) b) /\\ (1 < 2) /\\ (2 > 1)
LetSugar(x) == LET N == INSTANCE Naturals
                   M(p) == INSTANCE Inner WITH c <- x + p
               IN N!+(x, 1) + M(2)!Val
====
";
    let pm = parse_module(proofs_and_sugar, ModuleId(0)).expect("proofs & sugar must parse");
    assert!(
        pm.items
            .iter()
            .any(|it| matches!(it, ModuleItem::Theorem(t) if t.kind == crate::ast::TheoremKind::Axiom && t.name.as_deref() == Some("Ax")))
    );
    assert!(
        pm.items
            .iter()
            .any(|it| matches!(it, ModuleItem::Theorem(t) if t.kind == crate::ast::TheoremKind::Theorem && t.name.as_deref() == Some("Thm")))
    );

    // 4. C2 (I!-.(5)), C6 (valid <+>. subproofs & <+>. QED), C8 (test208 LEMMA/PROPOSITION/COROLLARY record fields).
    let c2_c6_c8 = "\
---- MODULE C2C6C8 ----
I == INSTANCE Integers
NegVal == I!-.(5)
THEOREM TopPlusQed == 1 = 1
  <+>. QED
THEOREM SubPlusNested == 1 = 1
  <+>. 1 = 1
  <+>. QED
  <0>2. QED
THEOREM SubPlusLeaf == 1 = 1
  <1>1. 1 = 1
    <+>. 1 = 1
      BY 1 = 1
    <2>2. QED
  <1>2. QED
Fields2(r) == r.LEMMA \\cup r.PROPOSITION \\cup r.COROLLARY \\cup [r EXCEPT !.LEMMA = 0]
RecCtor2 == [LEMMA |-> 1]
RecCtor3 == [COROLLARY |-> 2]
====
";
    assert!(parse_module(c2_c6_c8, ModuleId(0)).is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_3_operators_patterns_literals_and_temporal_syntax() {
    // 1. User-defined prefix (`-.`) and postfix (`^+`, `^*`, `^#`) operators.
    let prefix_postfix_ok = "\
---- MODULE M13PrefixPostfixOk ----
-. z == z
^+ x == x
x ^+ == x
x ^* == x
x ^# == x
CONSTANT -. _, _ ^+, _ ^*, _ ^#
Op(F(_)) == F(1)
M == INSTANCE Inner WITH -. <- -. , ^+ <- ^+ , ^* <- ^* , ^# <- ^#
LET_Def == LET -. u == u
               v ^+ == v
           IN -. (5) = ^+(5) /\\ 5^+ = 5^* /\\ 5^+^* = 5^#
Qual == M!-.(1) = M!-.
Prec1 == - 3^+
Prec2 == 2 ^ 3^+
Prec3(r, s) == r.a^+ /\\ s[1]^+
Parens == 2 * -.(3)
HO == Op(-.) /\\ Op(^+) /\\ Op(^*) /\\ Op(^#)
====
";
    assert!(
        parse_module(prefix_postfix_ok, ModuleId(0)).is_ok(),
        "valid prefix/postfix syntax failed to parse"
    );

    // Inspect AST shapes to verify precedence:
    // `- 3^+` parses as Neg(UserPostfix(3, ^+)) and `2 ^ 3^+` as Pow(2, UserPostfix(3, ^+)),
    // while `r.a^+` parses as UserPostfix(RecordField(r, a), ^+).
    let prec_ast = "\
---- MODULE M13PrecAst ----
A == - 3^+
B == 2 ^ 3^+
C(r) == r.a^+
D(s) == s[1]^+
E == 2^+^*
F == 2 * (- 3)
====
";
    let pm = parse_module(prec_ast, ModuleId(0)).expect("prec_ast must parse");
    let find_body = |name: &str| -> &Expr {
        pm.items
            .iter()
            .find_map(|it| match it {
                ModuleItem::OpDef(d) if d.name == name => Some(&d.body),
                _ => None,
            })
            .unwrap()
    };
    assert!(matches!(
        find_body("A"),
        Expr::Unary {
            op: UnaryOpAst::Neg,
            expr: inner,
            ..
        } if matches!(&**inner, Expr::UserPostfix { op, .. } if *op == "^+")
    ));
    assert!(matches!(
        find_body("B"),
        Expr::BinOp {
            op: BinOpAst::Pow,
            rhs,
            ..
        } if matches!(&**rhs, Expr::UserPostfix { op, .. } if *op == "^+")
    ));
    assert!(matches!(
        find_body("C"),
        Expr::UserPostfix { expr: inner, op, .. }
            if *op == "^+" && matches!(&**inner, Expr::FieldAccess { field, .. } if field == "a")
    ));
    assert!(matches!(
        find_body("D"),
        Expr::UserPostfix { expr: inner, op, .. }
            if *op == "^+" && matches!(&**inner, Expr::FuncApp { .. })
    ));
    assert!(matches!(
        find_body("E"),
        Expr::UserPostfix { expr: inner, op, .. }
            if *op == "^*" && matches!(&**inner, Expr::UserPostfix { op: op2, .. } if *op2 == "^+")
    ));

    // Invalid prefix / postfix / circled / real / temporal syntax (matching SANY rc=150).
    for bad in [
        "---- MODULE BadBareMinusDot ----\nA == -. 5\n====",
        "---- MODULE BadInfixMinusDot ----\nA == 10 -. 5\n====",
        "---- MODULE BadOpMinus ----\nA == Op(-)\n====",
        "---- MODULE BadMulUnary ----\nA == 2 * - 3\n====",
        "---- MODULE BadSlashNonAssoc ----\nA == 1 (/) 2 (/) 3\n====",
        "---- MODULE BadPlusOplus ----\nA == 1 + 2 (+) 3\n====",
        "---- MODULE BadMinusOminus ----\nA == 1 - 2 (-) 3\n====",
        "---- MODULE BadMulOdot ----\nA == 1 * 2 (.) 3\n====",
        "---- MODULE BadOdotOslash ----\nA == 1 (.) 2 (/) 3\n====",
        "---- MODULE BadOdotOtimes ----\nA == 1 (.) 2 (\\X) 3\n====",
        "---- MODULE BadSpacedPlus ----\nA == 1 ( + ) 2\n====",
        "---- MODULE BadLowerOtimes ----\nA == 1 (\\x) 2\n====",
        "---- MODULE BadBinDigit ----\nA == \\b2\n====",
        "---- MODULE BadOctDigit ----\nA == \\o8\n====",
        "---- MODULE BadHexDigit ----\nA == \\hG\n====",
        "---- MODULE BadEmptyHex ----\nA == \\h\n====",
        "---- MODULE BadEmptyBin ----\nA == \\b\n====",
        "---- MODULE BadEmptyOct ----\nA == \\o\n====",
        "---- MODULE BadLeadingDotReal ----\nA == .5\n====",
        "---- MODULE BadTrailingDotReal ----\nA == 1.\n====",
        "---- MODULE BadSubscriptReal ----\nA == [][x' = x]_1.5\n====",
        "---- MODULE BadEnabledCdot ----\nA == ENABLED B \\cdot C\n====",
        "---- MODULE BadWhilePlusNonAssoc ----\nA == P -+-> Q -+-> R\n====",
        "---- MODULE BadTempExistsTuple ----\nA == \\EE <<x>> : x = 1\n====",
        "---- MODULE BadTempForallTuple ----\nA == \\AA <<x>> : x = 1\n====",
        "---- MODULE BadTempExistsBounded ----\nA == \\EE x \\in {1} : x = 1\n====",
        "---- MODULE BadTempForallBounded ----\nA == \\AA x \\in {1} : x = 1\n====",
    ] {
        assert!(
            parse_module(bad, ModuleId(0)).is_err(),
            "SANY rejects this invalid module, so EisTLA must reject:\n{bad}"
        );
    }

    // 2. Valid circled ops precedence/assoc, flat & empty tuple binders across all 7 constructs,
    //    radix literals, Real literals vs `1..5`, and `\cdot` / `-+->` / `\AA` / `\EE`.
    let m13_ok = "\
---- MODULE M13AllOk ----
a (-) b == a
a (+) b == b
CirOk == 1 (-) 2 (+) 3 /\\ 1 - 2 (+) 3 /\\ 1 + 2 (/) 3
All7Binders(S) ==
    /\\ \\A <<a, b>> \\in S, c \\in S : a = b
    /\\ \\E <<a, b>> \\in S, <<>> \\in S, <<a>> \\in S : TRUE
    /\\ (CHOOSE <<a, b>> \\in S : TRUE) = <<1, 2>>
    /\\ {<<a, b>> \\in S : a = b} = {}
    /\\ {a + b : <<a, b>> \\in S} = {}
    /\\ [<<a, b>> \\in S |-> a + b] # <<>>
f[<<a, b>> \\in S] == a + b
g[<<>> \\in S] == 0
Radix == \\b101 + \\B10 + \\o77 + \\O10 + \\hFF + \\H1aBc - \\hFF
RealsAndRange == 1.5 = 1.5 /\\ 0.25 = 00.25 /\\ 1..5 = {1, 2, 3, 4, 5}
TempAndAction(A, B, P, Q) ==
    /\\ (A \\cdot B)
    /\\ (P -+-> Q)
    /\\ (\\EE x, y : x' = y)
    /\\ (\\AA x : x = x)
====
";
    let ok_pm = parse_module(m13_ok, ModuleId(0)).expect("valid M13 syntax must parse");
    // Ensure `1..5` is Range(Int(1), Int(5)), NOT Real!
    let reals_body = ok_pm
        .items
        .iter()
        .find_map(|it| match it {
            ModuleItem::OpDef(d) if d.name == "RealsAndRange" => Some(&d.body),
            _ => None,
        })
        .unwrap();
    let has_real_15 = matches!(
        reals_body,
        Expr::BinOp { op: BinOpAst::And, lhs, .. }
            if matches!(&**lhs, Expr::BinOp { op: BinOpAst::And, lhs: eq1, .. }
                if matches!(&**eq1, Expr::BinOp { op: BinOpAst::Eq, lhs: r1, .. }
                    if matches!(&**r1, Expr::Real(s, _) if s == "1.5")))
    );
    assert!(
        has_real_15,
        "expected Expr::Real(\"1.5\") in {reals_body:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn m1_3_iter2_sub_add_and_concat_precedence_parity() {
    let src = "\
---- MODULE M13Iter2Prec ----
EXTENDS Integers, Sequences
a (+) b == a + b
a (-) b == a - b
a ++ b == a + b
a -- b == a - b
AddThenSub == 1 + 2 - 3
CircAddThenSub == 1 (+) 2 (-) 3
CircAddThenSub2 == 1 (+) 2 - 3
AddThenCircSub == 1 + 2 (-) 3
PlusPlusMinusMinus == 1 ++ 2 -- 3
SubThenAdd == 1 - 2 + 3
CircSubThenAdd == 1 (-) 2 (+) 3
CircSubChain == 1 (-) 2 (-) 3
PlusConcat == 1 (+) <<2>> \\o <<3>>
MinusConcat == 1 - <<2>> \\o <<3>>
ConcatChain == <<1>> \\o <<2>> \\o <<3>>
NegConcat == - <<1>> \\o <<2>>
====
";
    let m = parse_module(src, ModuleId(0)).expect("valid precedence cases must parse");
    let find_body = |name: &str| {
        m.items
            .iter()
            .find_map(|item| match item {
                ModuleItem::OpDef(d) if d.name == name => Some(&d.body),
                _ => None,
            })
            .expect(name)
    };

    // `+`/`(+)`/`++` [10,10] is looser than `-`/`(-)`/`--` [11,11]: parses as `lhs + (mid - rhs)`.
    assert!(matches!(
        find_body("AddThenSub"),
        Expr::BinOp { op: BinOpAst::Add, rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::Sub, .. })
    ));
    assert!(matches!(
        find_body("CircAddThenSub"),
        Expr::BinOp { op: BinOpAst::UserInfix("\\oplus"), rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("\\ominus"), .. })
    ));
    assert!(matches!(
        find_body("CircAddThenSub2"),
        Expr::BinOp { op: BinOpAst::UserInfix("\\oplus"), rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::Sub, .. })
    ));
    assert!(matches!(
        find_body("AddThenCircSub"),
        Expr::BinOp { op: BinOpAst::Add, rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("\\ominus"), .. })
    ));
    assert!(matches!(
        find_body("PlusPlusMinusMinus"),
        Expr::BinOp { op: BinOpAst::UserInfix("++"), rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("--"), .. })
    ));

    // `-`/`(-)` followed by `+`/`(+)` parses left-to-right: `(1 - 2) + 3`.
    assert!(matches!(
        find_body("SubThenAdd"),
        Expr::BinOp { op: BinOpAst::Add, lhs, .. }
            if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::Sub, .. })
    ));
    assert!(matches!(
        find_body("CircSubThenAdd"),
        Expr::BinOp { op: BinOpAst::UserInfix("\\oplus"), lhs, .. }
            if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("\\ominus"), .. })
    ));
    assert!(matches!(
        find_body("CircSubChain"),
        Expr::BinOp { op: BinOpAst::UserInfix("\\ominus"), lhs, .. }
            if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::UserInfix("\\ominus"), .. })
    ));

    // `\o` [13,13] binds tighter than `+`, `-`, and unary `-`: `1 (+) (<<2>> \o <<3>>)`, `-(<<1>> \o <<2>>)`.
    assert!(matches!(
        find_body("PlusConcat"),
        Expr::BinOp { op: BinOpAst::UserInfix("\\oplus"), rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::Concat, .. })
    ));
    assert!(matches!(
        find_body("MinusConcat"),
        Expr::BinOp { op: BinOpAst::Sub, rhs, .. }
            if matches!(rhs.as_ref(), Expr::BinOp { op: BinOpAst::Concat, .. })
    ));
    assert!(matches!(
        find_body("ConcatChain"),
        Expr::BinOp { op: BinOpAst::Concat, lhs, .. }
            if matches!(lhs.as_ref(), Expr::BinOp { op: BinOpAst::Concat, .. })
    ));
    assert!(matches!(
        find_body("NegConcat"),
        Expr::Unary { op: UnaryOpAst::Neg, expr, .. }
            if matches!(expr.as_ref(), Expr::BinOp { op: BinOpAst::Concat, .. })
    ));

    // Conflicts matching SANY rc=150:
    // - `%` [10,11] conflicts with `+`, `(+)`, `-`, `(-)`, `%`
    // - `\o` [13,13] conflicts with `*`, `(.)`, `\div`, `(\X)`
    // - `-` conflicts with `(-)`, `--`
    for bad in [
        "---- MODULE M ----\nA == 7 % 4 + 1\n====",
        "---- MODULE M ----\nA == 1 + 7 % 4\n====",
        "---- MODULE M ----\nA == 7 % 4 - 1\n====",
        "---- MODULE M ----\nA == 10 - 7 % 4\n====",
        "---- MODULE M ----\nA == 10 - 7 * 2 % 4\n====",
        "---- MODULE M ----\nA == 7 % 4 (+) 1\n====",
        "---- MODULE M ----\nA == 7 % 4 (-) 1\n====",
        "---- MODULE M ----\nA == 1 - 2 (-)\n====",
        "---- MODULE M ----\nA == 1 - 2 (-) 3\n====",
        "---- MODULE M ----\nA == 1 (-) 2 - 3\n====",
        "---- MODULE M ----\nA == 1 * <<2>> \\o <<3>>\n====",
        "---- MODULE M ----\nA == 1 (.) <<2>> \\o <<3>>\n====",
        "---- MODULE M ----\nA == <<1>> \\o <<2>> * 3\n====",
        "---- MODULE M ----\nA == 1 \\div <<2>> \\o <<3>>\n====",
    ] {
        assert!(
            parse_module(bad, ModuleId(0)).is_err(),
            "expected parse conflict for: {bad}"
        );
    }
}

#[test]
fn m3_1_extract_embedded_cfg_handles_comments_offsets_and_errors() {
    use crate::{extract_embedded_cfg, extract_embedded_cfg_for, parse_cfg};

    let src = "\
---- MODULE Spec ----
(* ---- CONFIG IgnoredInsideModule ----
INIT Bogus
==== *)
Init == TRUE
====
\\* ---- CONFIG CommentedOut ----
---- CONFIG Spec ----
INIT Init
INVARIANT MissingInv
====
";
    let cfg_txt = extract_embedded_cfg_for(src, Some("Spec"))
        .expect("extract ok")
        .expect("found CONFIG block");
    let cfg = parse_cfg(&cfg_txt).expect("parse extracted cfg");
    assert_eq!(cfg.init.as_deref(), Some("Init"));
    assert_eq!(cfg.invariants, vec!["MissingInv"]);

    // Preserve 1-based line offsets across leading lines before CONFIG header.
    let err_src = "---- MODULE Spec ----\n====\n\n---- CONFIG Spec ----\nBOGUS_KEY foo\n====\n";
    let extracted = extract_embedded_cfg(err_src)
        .expect("extract ok")
        .expect("found block");
    let err = parse_cfg(&extracted).expect_err("unknown cfg key must error");
    assert_eq!(err.line, 5);

    // Unterminated CONFIG block must return CfgParseError.
    let unterminated = "---- MODULE Spec ----\n====\n---- CONFIG Spec ----\nINIT Init\n";
    let err = extract_embedded_cfg(unterminated).expect_err("unterminated block must error");
    assert!(err.message.contains("Unterminated"));

    // Multiline block comment closing on the `====` footer line (Bug 6) and on the `CONFIG` header line.
    let same_line_close = "\
---- MODULE SameLineClose ----
VARIABLE x
Init == x = 0
Next == x' = x
====
(* header comment
*) ---- CONFIG SameLineClose ----
INIT Init
(* multiline
comment *) ====
";
    let extracted_same = extract_embedded_cfg_for(same_line_close, Some("SameLineClose"))
        .expect("same-line comment close extract ok")
        .expect("found block");
    let cfg_same = parse_cfg(&extracted_same).expect("parse extracted same-line cfg");
    assert_eq!(cfg_same.init.as_deref(), Some("Init"));

    // Multiline block comment opening on the `====` footer line (D6_FooterMultilineTrailing)
    // while still ignoring `(* ==== *)` inside CONFIG.
    let footer_multiline = "\
---- MODULE FooterMultiline ----
VARIABLE x
Init == x = 0
Next == x' = x
==== (* trailing
module comment *)
---- CONFIG FooterMultiline ----
INIT Init
(* ==== *)
(*
====
*)
NEXT Next
==== (* trailing
multiline *)
";
    let extracted_footer = extract_embedded_cfg_for(footer_multiline, Some("FooterMultiline"))
        .expect("footer multiline trailing comment extract ok")
        .expect("found block");
    let cfg_footer = parse_cfg(&extracted_footer).expect("parse extracted footer-multiline cfg");
    assert_eq!(cfg_footer.init.as_deref(), Some("Init"));
    assert_eq!(cfg_footer.next.as_deref(), Some("Next"));
}

#[test]
fn tier1_standalone_use_hide_and_op_def_disambiguation() {
    use crate::ast::BinderPatAst;
    let src = "\
---- MODULE StandaloneUseHide ----
VARIABLE x
Init == x = 0
Next == x' = x
USE == 1
HIDE(a) == a + 1
LOCAL USE == 2
LEMMA TRUE
USE TRUE
USE ONLY Init DEF Next
HIDE DEF Init, HIDE
THEOREM T == TRUE
BY TRUE
USE DEF Init
Nested == \\E <<a, <<b, c>>>> \\in S : a = b
====
";
    let parsed = parse_module(src, ModuleId(0)).expect("standalone USE/HIDE must parse");
    assert!(
        parsed
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::OpDef(d) if d.name == "USE" && !d.is_local)),
        "USE == 1 must remain a normal OpDef"
    );
    assert!(
        parsed.items.iter().any(
            |it| matches!(it, ModuleItem::OpDef(d) if d.name == "HIDE" && d.params.len() == 1)
        ),
        "HIDE(a) == a + 1 must remain a normal OpDef"
    );
    assert!(
        parsed
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::OpDef(d) if d.name == "USE" && d.is_local)),
        "LOCAL USE == 2 must remain a normal local OpDef"
    );
    assert_eq!(
        parsed
            .items
            .iter()
            .filter(|it| matches!(it, ModuleItem::UseHide(_)))
            .count(),
        4,
        "expected 4 standalone ModuleItem::UseHide declarations"
    );
    let nested_body = parsed
        .items
        .iter()
        .find_map(|it| match it {
            ModuleItem::OpDef(d) if d.name == "Nested" => Some(&d.body),
            _ => None,
        })
        .expect("Nested op");
    assert!(matches!(
        nested_body,
        Expr::Exists { binders, .. }
            if matches!(
                &binders[0].pattern,
                BinderPatAst::Tuple(elems)
                    if matches!(
                        elems.as_slice(),
                        [
                            BinderPatAst::Single(a),
                            BinderPatAst::Tuple(inner)
                        ] if a == "a"
                            && matches!(
                                inner.as_slice(),
                                [BinderPatAst::Single(b), BinderPatAst::Single(c)]
                                    if b == "b" && c == "c"
                            )
                    )
            )
    ));

    for bad in [
        "---- MODULE BadLocalUse ----\nLOCAL USE TRUE\n====",
        "---- MODULE BadLocalHide ----\nLOCAL HIDE DEF Foo\n====",
    ] {
        parse_module(bad, ModuleId(0)).expect_err("LOCAL USE/HIDE must be rejected");
    }
}

#[test]
fn tier1_nested_tuple_binders_all_constructs() {
    for src in [
        "---- MODULE N1 ----\nA == \\A <<a, <<b, c>>>> \\in S : TRUE\n====",
        "---- MODULE N2 ----\nA == \\E <<a, <<b, <<c, d>>>>>> \\in S : TRUE\n====",
        "---- MODULE N3 ----\nA == CHOOSE <<a, <<b, c>>>> \\in S : TRUE\n====",
        "---- MODULE N4 ----\nA == {<<a, <<b, c>>>> \\in S : TRUE}\n====",
        "---- MODULE N5 ----\nA == {a + b + c : <<a, <<b, c>>>> \\in S}\n====",
        "---- MODULE N6 ----\nA == [<<a, <<b, c>>>> \\in S |-> a + b + c]\n====",
        "---- MODULE N7 ----\nf[<<a, <<b, c>>>> \\in S] == a + b + c\n====",
    ] {
        parse_module(src, ModuleId(0)).unwrap_or_else(|e| panic!("failed on {src}: {e}"));
    }
}

#[test]
fn tier1_cfg_param_assign_and_mod_assign() {
    let cfg = parse_cfg(
        "CONSTANT\n\
         F(1) = 99\n\
         G(1, \"k\") = [a |-> 2]\n\
         ScopedC = 8\n\
         ScopedC = [f08_submod] 7\n\
         R = [k |-> 1]\n\
         (+) <- MyPlus\n",
    )
    .expect("cfg with param assign and mod assign must parse");
    assert_eq!(
        cfg.constants,
        vec![
            ConstBinding::ParamAssign {
                lhs: "F".to_owned(),
                args: vec![CfgValue::Int(1)],
                value: CfgValue::Int(99),
                line: 2,
            },
            ConstBinding::ParamAssign {
                lhs: "G".to_owned(),
                args: vec![CfgValue::Int(1), CfgValue::Str("k".to_owned())],
                value: CfgValue::Record(vec![("a".to_owned(), CfgValue::Int(2))]),
                line: 3,
            },
            ConstBinding::Assign {
                lhs: "ScopedC".to_owned(),
                value: CfgValue::Int(8),
                line: 4,
            },
            ConstBinding::ModAssign {
                lhs: "ScopedC".to_owned(),
                module: "f08_submod".to_owned(),
                value: CfgValue::Int(7),
                line: 5,
            },
            ConstBinding::Assign {
                lhs: "R".to_owned(),
                value: CfgValue::Record(vec![("k".to_owned(), CfgValue::Int(1))]),
                line: 6,
            },
            ConstBinding::Substitute {
                lhs: "(+)".to_owned(),
                rhs: "MyPlus".to_owned(),
                line: 7,
            },
        ]
    );

    for bad in [
        "CONSTANT F() = 1\n",
        "CONSTANT F(1) <- G\n",
        "CONSTANT ScopedC = [Mod]\n",
    ] {
        parse_cfg(bad).expect_err("invalid parameterized or mod-assign cfg must error");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier1_use_hide_bracket_and_rbracket_under_disambiguation() {
    let standalone_cases = [
        ("USE [a |-> 1].a = 1", 1usize),
        ("HIDE [a |-> 1].a = 1", 1),
        ("USE [y \\in {1} |-> y][1] = 1", 1),
        ("USE [a \\in [1..2 -> 1..2] |-> a][1][1] = 1", 1),
        ("USE f[1] = 1", 1),
        ("USE f[[A]_v] = 1", 1),
        ("USE <<1, 2>> = <<1, 2>>", 1),
        ("USE (1 = 1)", 1),
        ("USE 1 = 1", 1),
        ("USE ONLY [a |-> 1].a = 1", 1),
    ];
    for (stmt, expected_use_hide) in standalone_cases {
        let src = format!(
            "---- MODULE UseHideBracket ----\n\
             VARIABLE x\n\
             Init == x = 0\n\
             Next == x' = x\n\
             {stmt}\n\
             ====\n"
        );
        let parsed = parse_module(&src, ModuleId(0))
            .unwrap_or_else(|e| panic!("failed to parse `{stmt}`: {e}"));
        assert_eq!(
            parsed
                .items
                .iter()
                .filter(|it| matches!(it, ModuleItem::UseHide(_)))
                .count(),
            expected_use_hide,
            "expected standalone UseHide for `{stmt}`"
        );
    }

    let theorem_by_src = "\
---- MODULE TheoremByBracket ----
THEOREM T == TRUE
BY f[1] = 1
====
";
    let parsed_thm = parse_module(theorem_by_src, ModuleId(0))
        .expect("THEOREM T == TRUE BY f[1] = 1 must parse");
    assert!(
        parsed_thm
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::Theorem(_))),
        "expected Theorem item"
    );

    let func_def_src = "\
---- MODULE UseHideFuncDefs ----
USE[x \\in {1}] == x
HIDE[x \\in {1}] == x + 1
LOCAL USE[x \\in {1}] == x
f[x \\in [a |-> 1]] == x
THEOREM T == TRUE
<1>1. DEFINE g[x \\in {[A]_v}] == x
      H(z) == z + 1
<1> QED
====
";
    let parsed_defs =
        parse_module(func_def_src, ModuleId(0)).expect("USE/HIDE/DEFINE func defs must parse");
    assert!(
        parsed_defs
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(f) if f.name == "USE" && !f.is_local)),
        "USE[x \\in {{1}}] == x must remain a non-local FuncDef"
    );
    assert!(
        parsed_defs
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(f) if f.name == "HIDE" && !f.is_local)),
        "HIDE[x \\in {{1}}] == x + 1 must remain a non-local FuncDef"
    );
    assert!(
        parsed_defs
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(f) if f.name == "USE" && f.is_local)),
        "LOCAL USE[x \\in {{1}}] == x must remain a local FuncDef"
    );
    assert!(
        parsed_defs
            .items
            .iter()
            .any(|it| matches!(it, ModuleItem::FuncDef(f) if f.name == "f")),
        "f[x \\in [a |-> 1]] == x must remain a FuncDef"
    );

    for bad in [
        "---- MODULE BadLocalUseBracket ----\nLOCAL USE [a |-> 1].a = 1\n====",
        "---- MODULE BadLocalHideBracket ----\nLOCAL HIDE [a |-> 1].a = 1\n====",
    ] {
        let err = parse_module(bad, ModuleId(0)).expect_err("LOCAL USE/HIDE [...] must error");
        let msg = err.to_string();
        assert!(
            msg.contains("`LOCAL` is not allowed before USE/HIDE"),
            "unexpected error for `{bad}`: {msg}"
        );
    }

    // INSTANCE ... WITH Op <- + followed by standalone USE / HIDE DEF / USE[...] == ...
    for (tail, expect_use_hide) in [
        ("USE [a |-> 1].a = 1", true),
        ("USE TRUE", true),
        ("HIDE DEF Foo", true),
        ("USE[y \\in {1}] == y", false),
        ("USE == 42", false),
    ] {
        let src = format!(
            "---- MODULE WithOpFollowedByUseHide ----\n\
             Foo == 1\n\
             M == INSTANCE SubWith WITH a <- [x |-> 1], Op <- +\n\
             {tail}\n\
             VARIABLE x\n\
             Init == x = M!Val\n\
             Next == x' = x\n\
             ====\n"
        );
        let parsed = parse_module(&src, ModuleId(0))
            .unwrap_or_else(|e| panic!("failed to parse `Op <- +` followed by `{tail}`: {e}"));
        assert!(
            parsed.items.iter().any(
                |it| matches!(it, ModuleItem::Instance(inst) if inst.alias.as_deref() == Some("M"))
            ),
            "expected INSTANCE M in `{tail}`"
        );
        assert_eq!(
            parsed
                .items
                .iter()
                .any(|it| matches!(it, ModuleItem::UseHide(_))),
            expect_use_hide,
            "unexpected UseHide presence for `{tail}`"
        );
    }

    // WITH Op <- USE (where USE is a defined operator) must still parse cleanly.
    let use_rhs_src = "\
---- MODULE WithOpUseRhs ----
USE(p, q) == p + q
M == INSTANCE SubWith WITH a <- [x |-> 1], Op <- USE
N == INSTANCE SubWith WITH Op <- USE, a <- [x |-> 1]
VARIABLE x
Init == x = M!Val + N!Val
Next == x' = x
====
";
    let parsed_use_rhs =
        parse_module(use_rhs_src, ModuleId(0)).expect("WITH Op <- USE must parse cleanly");
    assert_eq!(
        parsed_use_rhs
            .items
            .iter()
            .filter(|it| matches!(it, ModuleItem::Instance(_)))
            .count(),
        2
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn tier2_proof_and_use_hide_ast_preserved() {
    use crate::ast::{
        ProofAst, ProofDefRefAst, ProofDefineItemAst, ProofFactAst, ProofStepBodyAst,
    };
    use crate::lexer::ProofStepKind;

    let src = "\
---- MODULE ProofAstPreserved ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
USE ONLY Init = 0 DEF Init, +
THEOREM T == ASSUME NEW n \\in Nat PROVE n = n
<1>a. TAKE k \\in {1, 2}
<1>b. DEFINE H(z) == z + 1
             f[m \\in 1..2] == m
<1>c. PICK w \\in {1} : w = 1
  OBVIOUS
<1>d. SUFFICES ASSUME NEW y \\in Nat PROVE y = y
  OBVIOUS
<1>e. CASE k = 1
  OBVIOUS
<1>f. HAVE k \\in Nat
<1>g. WITNESS 1, 2
<1>h. USE DEF H
<1>i. HIDE DEF f
<1> QED
  BY ONLY <1>a, <1>c!1 DEF H, f, ^+
====
";
    let parsed = parse_module(src, ModuleId(0)).expect("proof AST must parse");
    let uh = parsed
        .items
        .iter()
        .find_map(|it| match it {
            ModuleItem::UseHide(u) => Some(u),
            _ => None,
        })
        .expect("top-level UseHide");
    assert!(uh.is_use);
    assert!(uh.only);
    assert_eq!(uh.facts.len(), 1);
    assert!(matches!(&uh.facts[0], ProofFactAst::Expr(_)));
    assert_eq!(uh.defs.len(), 2);
    assert!(matches!(&uh.defs[0], ProofDefRefAst::Expr(Expr::Ident(n, _)) if n == "Init"));
    assert!(matches!(&uh.defs[1], ProofDefRefAst::Symbol(s, _) if s == "+"));

    let thm = parsed
        .items
        .iter()
        .find_map(|it| match it {
            ModuleItem::Theorem(t) => Some(t),
            _ => None,
        })
        .expect("theorem T");
    let Some(ProofAst::Steps { steps, .. }) = &thm.proof else {
        panic!("expected Steps proof, got {:?}", thm.proof);
    };
    assert_eq!(steps.len(), 10);
    assert!(matches!(steps[0].kind, ProofStepKind::Level(1)));
    assert_eq!(steps[0].name.as_deref(), Some("a"));
    assert!(matches!(steps[0].body, ProofStepBodyAst::Take(_)));
    assert!(matches!(
        &steps[1].body,
        ProofStepBodyAst::Define(items)
            if matches!(items.as_slice(), [ProofDefineItemAst::OpDef(_), ProofDefineItemAst::FuncDef(_)])
    ));
    assert!(matches!(steps[2].body, ProofStepBodyAst::Pick { .. }));
    assert!(steps[2].subproof.is_some());
    assert!(matches!(steps[3].body, ProofStepBodyAst::Suffices(_)));
    assert!(matches!(steps[4].body, ProofStepBodyAst::Case(_)));
    assert!(matches!(steps[5].body, ProofStepBodyAst::Have(_)));
    assert!(matches!(
        &steps[6].body,
        ProofStepBodyAst::Witness(exprs) if exprs.len() == 2
    ));
    assert!(matches!(steps[7].body, ProofStepBodyAst::Use(_)));
    assert!(matches!(steps[8].body, ProofStepBodyAst::Hide(_)));
    assert!(matches!(steps[9].body, ProofStepBodyAst::Qed));
    let Some(ProofAst::By {
        only, facts, defs, ..
    }) = steps[9].subproof.as_deref()
    else {
        panic!("expected QED BY proof");
    };
    assert!(*only);
    assert!(matches!(
        facts.as_slice(),
        [
            ProofFactAst::StepRef {
                kind: ProofStepKind::Level(1),
                name: Some(a),
                selectors: sel_a,
                ..
            },
            ProofFactAst::StepRef {
                kind: ProofStepKind::Level(1),
                name: Some(c),
                selectors: sel_c,
                ..
            }
        ] if a == "a" && c == "c" && sel_a.is_empty() && sel_c.len() == 1 && sel_c[0].0 == "1"
    ));
    assert!(matches!(
        defs.as_slice(),
        [
            ProofDefRefAst::Expr(Expr::Ident(h, _)),
            ProofDefRefAst::Expr(Expr::Ident(f, _)),
            ProofDefRefAst::Symbol(post, _),
        ] if h == "H" && f == "f" && post == "^+"
    ));
}

#[test]
fn tier2_proof_syntax_rejects_by_obvious_and_empty_by_use_hide() {
    use crate::ast::{ProofAst, ProofFactAst};

    let bad_specs = [
        "---- MODULE Bad ----\nTHEOREM T == TRUE BY OBVIOUS\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE BY OMITTED\n====",
        "---- MODULE Bad ----\nOBVIOUS == TRUE\n====",
        "---- MODULE Bad ----\nOMITTED == TRUE\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE BY\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE BY ONLY\n====",
        "---- MODULE Bad ----\nUSE\n====",
        "---- MODULE Bad ----\nUSE ONLY\n====",
        "---- MODULE Bad ----\nHIDE\n====",
    ];
    for src in bad_specs {
        assert!(
            parse_module(src, ModuleId(0)).is_err(),
            "expected syntax error for:\n{src}"
        );
    }

    let sel_mod = parse_module(
        "---- MODULE StepSel ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1> QED BY <1>1!1, <1>1!:\n====",
        ModuleId(0),
    )
    .expect("step selectors must parse");
    let ModuleItem::Theorem(thm) = &sel_mod.items[0] else {
        panic!("expected theorem");
    };
    let Some(ProofAst::Steps { steps, .. }) = thm.proof.as_ref() else {
        panic!("expected step proof");
    };
    let Some(ProofAst::By { facts, .. }) = steps[1].subproof.as_deref() else {
        panic!("expected QED BY");
    };
    assert!(matches!(
        facts.as_slice(),
        [
            ProofFactAst::StepRef { selectors: s1, .. },
            ProofFactAst::StepRef { selectors: s2, .. },
        ] if s1.len() == 1 && s1[0].0 == "1" && s2.len() == 1 && s2[0].0 == ":"
    ));
}

#[test]
fn tier3_proof_step_ref_in_expressions_positive_and_negative() {
    use crate::ast::{ProofAst, ProofFactAst, ProofStepBodyAst, TheoremStmtAst};

    let ok_src = "\
---- MODULE StepRefExprOk ----
THEOREM T == 1 = 1
  <1>a. 1 = 1
  <2>1. <1>a!1
  <2>2. <1>a /\\ TRUE
  <2>3. <1>a!1!2
  <2>4. <1>a!:
  <2> QED BY <1>a /\\ TRUE
  <1> QED
====";
    let m = parse_module(ok_src, ModuleId(0)).expect("StepRef expressions in proof must parse");
    let ModuleItem::Theorem(thm) = &m.items[0] else {
        panic!("expected theorem");
    };
    let Some(ProofAst::Steps { steps, .. }) = thm.proof.as_ref() else {
        panic!("expected step proof");
    };
    let Some(ProofAst::Steps {
        steps: sub_steps, ..
    }) = steps[0].subproof.as_deref()
    else {
        panic!("expected subproof");
    };
    assert!(matches!(
        &sub_steps[0].body,
        ProofStepBodyAst::Stmt(TheoremStmtAst::Expr(Expr::StepRef {
            level: 1,
            name,
            selectors,
            ..
        })) if name == "a" && selectors.len() == 1 && selectors[0].0 == "1"
    ));
    assert!(matches!(
        &sub_steps[1].body,
        ProofStepBodyAst::Stmt(TheoremStmtAst::Expr(Expr::BinOp {
            lhs,
            ..
        })) if matches!(lhs.as_ref(), Expr::StepRef { level: 1, name, selectors, .. } if name == "a" && selectors.is_empty())
    ));
    assert!(matches!(
        &sub_steps[2].body,
        ProofStepBodyAst::Stmt(TheoremStmtAst::Expr(Expr::StepRef {
            level: 1,
            name,
            selectors,
            ..
        })) if name == "a" && selectors.len() == 2 && selectors[0].0 == "1" && selectors[1].0 == "2"
    ));
    assert!(matches!(
        &sub_steps[3].body,
        ProofStepBodyAst::Stmt(TheoremStmtAst::Expr(Expr::StepRef {
            level: 1,
            name,
            selectors,
            ..
        })) if name == "a" && selectors.len() == 1 && selectors[0].0 == ":"
    ));
    let Some(ProofAst::By { facts, .. }) = sub_steps[4].subproof.as_deref() else {
        panic!("expected QED BY");
    };
    assert!(matches!(
        facts.as_slice(),
        [ProofFactAst::Expr(Expr::BinOp { lhs, .. })]
            if matches!(lhs.as_ref(), Expr::StepRef { level: 1, name, selectors, .. } if name == "a" && selectors.is_empty())
    ));

    let bad_specs = [
        "---- MODULE Bad ----\nInv == <1>1\n====",
        "---- MODULE Bad ----\nTHEOREM T == <1>1\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1>2. <1>1. /\\ TRUE\n<1> QED\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1>2. <*> /\\ TRUE\n<1> QED\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1>2. <1>\n<1> QED\n====",
        "---- MODULE Bad ----\nTHEOREM T == TRUE\n<1>1. 1 = 1\n<1>2. <1>1!\n<1> QED\n====",
    ];
    for src in bad_specs {
        assert!(
            parse_module(src, ModuleId(0)).is_err(),
            "expected syntax error for:\n{src}"
        );
    }
}

#[test]
fn cfg_accepts_digit_prefixed_identifiers() {
    let cfg = parse_cfg(
        "SPECIFICATION Spec\nINVARIANT 1Inv 2aInv 3_a\nPROPERTY 4Prop\nCONSTANT 1C <- 2C\n",
    )
    .expect("cfg with digit-prefixed identifiers should parse");
    assert_eq!(cfg.invariants, vec!["1Inv", "2aInv", "3_a"]);
    assert_eq!(cfg.properties, vec!["4Prop"]);
    assert_eq!(
        cfg.constants,
        vec![ConstBinding::Substitute {
            lhs: "1C".to_owned(),
            rhs: "2C".to_owned(),
            line: 4,
        }]
    );
    assert!(parse_cfg("INVARIANT 1_2\n").is_err());
}

#[test]
fn lexer_expands_tabs_to_four_space_stops() {
    let src = "\
---- MODULE TabStop ----
VARIABLE x
Inv == /\\ x = 1
\t   /\\ \\/ x = 1
\t   \t\t/\\ x' = x
       \t\t/\\ TRUE
\t\t\t\t\t\t/\\ x # 0
====";
    let m = parse_module(src, ModuleId(0)).expect("4-space tab stops align junctions");
    assert_ne!(m.items.as_slice(), []);
}

#[test]
fn parses_suite_op_params_lambdas_labels_and_tlaps_shorthands() {
    let src = "\
---- MODULE SyntaxSuiteAndTlaps ----
CONSTANTS A, B
H(_--_, -._) == 1 -- 2
LeftPct == 1 %% 2 %% 3 = <<<<1, 2>>, 3>>
CompTest == H(\\cdot, -.)
TempOps(F(_)) == F([]) /\\ F(<>) /\\ F(ENABLED) /\\ F(UNCHANGED) /\\ F(') /\\ F(-+->)
LabeledOp(x, y) == Lab(x, y) :: x = y
QualAt(O) == O!(1)!@
THEOREM T == ASSUME STATE P PROVE P = P
<1> DEFINE D == 1
<1> Q == 2
<1>1. SUFFICES \\E v \\in {1} : v = 1
  OBVIOUS
<1>2. <1>1!1!(1)
  OBVIOUS
<1>3. QED
  OBVIOUS
====";
    let m = parse_module(src, ModuleId(0)).expect("suite and TLAPS syntax must parse cleanly");
    assert_ne!(m.items.as_slice(), []);
}
