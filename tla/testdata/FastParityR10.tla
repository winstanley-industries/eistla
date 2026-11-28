--------------------------- MODULE FastParityR10 ---------------------------
(* Parity suite exercising Round 10 semantics across both TLC v1.7.4 and    *)
(* the compiled native Rust engine (`--engine=both`).                       *)
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

VARIABLE x

App1(Op(_), v) == Op(v)

RECURSIVE FwdPos(_)
FwdUse(s) == SelectSeq(s, FwdPos)
FwdPos(n) == n > 0

RECURSIVE FwdCount(_)
FwdCountWrap(n) == FwdCount(n)
FwdCount(n) == IF n = 0 THEN 0 ELSE 1 + FwdCount(n - 1)

With(f, k, v) == [y \in {k} \cup DOMAIN f |-> IF y = k THEN v ELSE f[y]]

InitOk == x = 0
NextOk == x' = 1 - x
SpecOk == InitOk /\ [][NextOk]_x

InvOk ==
    /\ x \in {0, 1}
    /\ (([k \in {Nat} \cup DOMAIN <<>> |-> IF k = Nat THEN 9 ELSE <<>>[k]][Nat] = 9))
    /\ (App1(-., 5 + x - x) = -5)
    /\ (App1(Head, <<1 + x, 2>>) = 1 + x)
    /\ (FwdUse(<<0, 1, 2, 0>>) = <<1, 2>> /\ FwdCountWrap(x + 2) = x + 2)

PropLetParam ==
    LET LocalP(v) == [](x \in {0, v})
    IN LocalP(1)

InitRandLet == x = 0 /\ LET r == RandomElement(1..1000000) IN r = r
NextRandStay == x' = x
InvRand == x = 0

InvFuncWithValOrder ==
    (x = x) /\ (With([k \in {Nat} |-> 1], 1, Assert(FALSE, "VAL_SHOULD_NOT_RUN"))[1] = 2)

InvFuncWithIncompLazy ==
    (x = x) /\ (With([k \in {Nat} |-> 1], 1, 2)[1] = 2)

InvFuncCombineIncompLazy ==
    (x = x) /\ ((((<<Nat>> :> 10) @@ (1 :> 20))[1] = 20))

InvAssertTrueStrict ==
    (x = x) /\ Assert(TRUE, 1 \div 0)

InitZeroToOne == x = 0
NextZeroToOne == x = 0 /\ x' = 1
InitConstraintAssert == Assert(FALSE, "INIT_CONSTRAINT_ASSERT_BOOM")
ConstraintAssert == Assert(x < 1, "CONSTRAINT_ASSERT_BOOM")
ActionConstraintAssert == Assert(x' = 0, "ACTION_CONSTRAINT_ASSERT_BOOM")

InitLtl == x = 0
NextLtl == (x = 0 /\ x' \in {0, 1}) \/ (x = 1 /\ x' = 1)
SpecLtl == InitLtl /\ [][NextLtl]_x
PropStateLet == LET p == (x = 0) IN []<>(p)

InitSf == x = 0
BAct == x = 2 /\ x' = 3
NextSf ==
    \/ (x = 0 /\ x' \in {1, 2})
    \/ (x = 1 /\ x' = 0)
    \/ (x = 2 /\ x' \in {0, 3})
    \/ (x = 3 /\ x' = 3)
SpecSf == InitSf /\ [][NextSf]_x /\ SF_x(BAct)
PropSfSubScc == <>(x = 3)
============================================================================
