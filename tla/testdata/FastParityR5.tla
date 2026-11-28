--------------------------- MODULE FastParityR5 ----------------------------
(* Parity suite exercising remediation Step 5 semantics across both TLC     *)
(* v1.7.4 and the compiled native Rust engine (`--engine=both`).            *)
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

CONSTANT SymSet

VARIABLES x, y

Sym == Permutations(SymSet)

EqOneConst(v) == v = 1
EqTwoAct(v) == v = 2 /\ y' = 2
ApplyAct(q) == q /\ y' = 1

Init == x = 0 /\ y = 0

Next ==
    \/ (x = 0 /\ y = 0 /\ LET a == x' b == y' IN x' = 1 /\ b = a)
    \/ (x = 1 /\ y = 1 /\ LET v == x' p == (y' = 2) IN v \in {0, 2} /\ p)
    \/ (x = 2 /\ y = 2 /\ EqOneConst(x') /\ y' = 0)
    \/ (x = 1 /\ y = 0 /\ EqTwoAct(x'))
    \/ (x = 0 /\ y = 2 /\ ApplyAct(x' = 0))
    \/ (x = 0 /\ y = 1 /\ UNCHANGED <<x, y>>)

Inv ==
    /\ x \in {0, 1, 2}
    /\ y \in {0, 1, 2}
    /\ ({} \X Nat) = {}
    /\ LET RECURSIVE Even1(_), Odd1(_)
           Even1(n) == IF n = 0 THEN 1 ELSE Odd1(n - 1)
           Odd1(n)  == IF n = 0 THEN 0 ELSE Even1(n - 1)
           x1 == Even1(4)
           k2 == 42
           RECURSIVE Even2(_), Odd2(_)
           Even2(n) == IF n = 0 THEN k2 ELSE Odd2(n - 1)
           Odd2(n)  == IF n = 0 THEN 0 ELSE Even2(n - 1)
           RECURSIVE Even3(_), Odd3(_)
           Even3(n) == IF n = 0 THEN 10 ELSE Odd3(n - 1)
           x3 == Even3(2)
           Odd3(n)  == IF n = 0 THEN x3 ELSE Even3(n - 1)
           RECURSIVE EvenA(_), x0, OddA(_)
           x0 == EvenA(2)
           EvenA(n) == IF n = 0 THEN 10 ELSE OddA(n - 1)
           OddA(n)  == IF n = 0 THEN x0 ELSE EvenA(n - 1)
       IN x1 = 1 /\ Even2(2) = 42 /\ Odd2(1) = 42 /\ Odd3(1) = 10 /\ Odd3(0) = 10 /\ OddA(1) = 10
    /\ LET BigFn == [k \in {{{}}, {{1}}, {{2}}, {{3}}, {{4}}, {{5}}, {{6}}} |-> 0]
       IN [BigFn EXCEPT ![SUBSET {}] = 99][{{}}] = 99

SymInit == x \in SymSet /\ y = 0
SymToggleNext == \E n \in SymSet : x' = n /\ y' = 1 - y
SymSpecPass == SymInit /\ [][SymToggleNext]_<<x, y>> /\ WF_<<x, y>>(SymToggleNext)
SymSpecFail == SymInit /\ [][SymToggleNext]_<<x, y>>
SymEventuallyOne == []<>(y = 1)

ErrNatUnionSelfEq == (Nat \cup {1}) = (Nat \cup {1})
ErrLetAliasSelfEq == LET S == Nat \cup {1} IN S = S
ErrNatCrossIntEqScalar == (Nat \X Int) = 42
ErrEmptyCrossNatEqScalar == ({} \X Nat) = 42
ErrNatInSmallIntSet == Nat \in {0, 1}
ErrSeqExceptNonInt == [<<1>> EXCEPT !["a"] = 2] = <<1>>

LOCAL IdR6(p) == p
LOCAL StepR6 == IdR6(x' = 1 - x)
ApplyR6(F(_), arg) == F(arg)
FirstOrderLazyR6(v) == IF TRUE THEN 1 ELSE v

InitR6 == x = 0 /\ y = 0

NextR6 ==
    \/ (x = 0 /\ y = 0 /\ ApplyR6(LAMBDA a : a = 1 - x, x') /\ (LET EqL(v) == v = 1 - y IN EqL(y')))
    \/ (x = 1 /\ y = 1 /\ (LET InL(v) == v \in {0, 1} IN InL(x')) /\ (LET RECURSIVE p  p == (y' = 0) IN p /\ p))
    \/ (x = 0 /\ y = 0 /\ StepR6 /\ (LET RECURSIVE a, b  a == IF FALSE THEN b ELSE (y' = 0)  b == IF FALSE THEN a ELSE FALSE IN a))
    \/ (x = 1 /\ y = 0 /\ StepR6 /\ y' = 0)

InvR6 ==
    /\ x \in {0, 1}
    /\ y \in {0, 1}
    /\ (LET RECURSIVE a, b
            a == IF FALSE THEN b ELSE 7
            b == IF FALSE THEN a ELSE 8
        IN a = 7 /\ b = 8)
    /\ { <<{} \X Nat>>, <<{}>> } = { <<{}>> }
    /\ Cardinality({ <<{} \X Nat>>, <<{}>> }) = 1
    /\ ApplyR6(FirstOrderLazyR6, 1 \div 0) = 1

SymP1Init == x \in SymSet /\ y = 0
SymP1Stay == x' = x /\ y' = y
SymP1Swap == \E p \in SymSet : p # x /\ x' = p /\ y' = y
SymP1Next == SymP1Stay \/ SymP1Swap
SymP1Spec == SymP1Init /\ [][SymP1Next]_<<x, y>> /\ WF_<<x, y>>(SymP1Swap)

InvFuncLazyKey == [k \in {<<Nat>>} |-> 1][<<1>>] = 1
InvSetCapLazy == ({<<Nat>>} \cap {<<1>>}) = {}
InvSetMinusKey == ({<<Nat>>} \ {<<1>>}) = {<<Nat>>}
InvBigFnMinus == LET BigFn == [k \in {<<1>>, <<2>>, <<3>>, <<4>>, <<5>>, <<6>>, <<7>>} |-> 0] IN [BigFn EXCEPT ![<<Nat>>] = 1][<<1>>] = 0
InvSetSubLazySelf == {<<(Nat \cup {1})>>} \subseteq {<<(Nat \cup {1})>>}
InvRecExceptInt == [[a |-> 1] EXCEPT ![42] = 2].a = 1
InvRecExceptNat == [[a |-> 1] EXCEPT ![Nat] = 2].a = 1
InvTupleNatMask == <<1, Nat>> \in {0, 1}
InvNatEqStr == Nat = STRING
InvZeroRecSelfCycle == LET RECURSIVE a  a == a + 1 IN a = 1

PrimeParamR7(p) == IF p = 0 THEN p' ELSE 0
CallHOF_R7(F(_)) == LET q == F(1) IN (x' = 0 /\ q = 0) \/ (x' = 1 /\ q = 1)

InitR7 == x = 0 /\ y = 0

NextR7 ==
    \/ (x = 0 /\ y = 0 /\
        LET RECURSIVE EvenM1(_), OddM1(_)
            EvenM1(n) == IF n = 0 THEN x' ELSE OddM1(n - 1)
            OddM1(n) == IF n = 0 THEN 0 ELSE EvenM1(n - 1)
            q == OddM1(1)
        IN (x' = 0 /\ q = 0 /\ y' = 1) \/ (x' = 1 /\ q = 1 /\ y' = 1))
    \/ (x = 0 /\ y = 1 /\
        LET p == x'
            RECURSIVE EvenM2(_), OddM2(_)
            EvenM2(n) == IF n = 0 THEN p ELSE OddM2(n - 1)
            OddM2(n) == IF n = 0 THEN 0 ELSE EvenM2(n - 1)
            q == OddM2(1)
        IN (x' = 0 /\ q = 0 /\ y' = 2) \/ (x' = 1 /\ q = 1 /\ y' = 2))
    \/ (x = 1 /\ y = 1 /\
        LET RECURSIVE EvenM3(_), OddM3(_)
            EvenM3(n) == IF n = 0 THEN x' ELSE OddM3(n - 1)
            OddM3(n) == IF n = 0 THEN 0 ELSE EvenM3(n - 1)
        IN CallHOF_R7(OddM3) /\ y' = 3)
    \/ (x = 1 /\ y = 2 /\
        LET p == x'
            Fm(a) == p + a
            q == Fm(0)
        IN (x' = 0 /\ q = 0 /\ y' = 4) \/ (x' = 1 /\ q = 1 /\ y' = 4))
    \/ (x = 0 /\ y = 3 /\
        ApplyR6(LAMBDA p : LET t == p IN t, x' = 2) /\
        y' = 3 /\
        PrimeParamR7(x + (1 \div (y - 2)) - 1) = 2)
    \/ (((x = 0 /\ y = 2) \/ (x = 1 /\ y = 3) \/ (x = 0 /\ y = 4) \/ (x = 1 /\ y = 4) \/ (x = 2 /\ y = 3)) /\
        x' = x /\ y' = y /\ UNCHANGED -x /\ ENABLED (x' = -x /\ y' = y))

InvR7 ==
    /\ x \in {0, 1, 2}
    /\ y \in 0..4
    /\ -x = 0 - x
    /\ (({} \X Nat) \cap ({} \X Nat)) = {}
    /\ ~(<<1, Nat>> = <<2, Nat>>)
    /\ ~(<<1, Nat>> = <<1>>)
    /\ ~([a |-> 1, b |-> Nat] = [a |-> 2, b |-> 1])
    /\ ~([a |-> 1, b |-> Nat] = [a |-> 2])
    /\ ~({<<Nat>>} = {0, 1})
    /\ ~({<<Nat>>} = {})

ErrR7SeqExceptField == [<<1>> EXCEPT !.a = 2] = <<1>>
ErrR7EmptySeqExceptField == [<<>> EXCEPT !.a = 2] = <<>>
ErrR7TupNatEqScalar == <<1, Nat>> = 42
ErrR7RecNatEqScalar == [a |-> Nat] = 42
ErrR7ConstTupNatInInt2 == <<2, Nat>> \in {0, 2}
ErrR7StateTupNatInInt64 == <<x, Nat>> \in {0, 64}
ErrR7StateTupNatInMixed == <<x, Nat>> \in {0, "a"}
ErrR7TupNatInUnionMask == <<1, Nat>> \in ({0, 1} \cup {2})
ErrR7FilteredDomKey == [y2 \in {k \in {<<1, Nat>>} : k = 1} |-> 1 \div 0] = <<>>
ErrR7EmptyCrossSubset == SUBSET ({} \X Nat) = {{}}

R8Apply(F(_), a) == F(a)
R8ApplyHO(Op(_)) == ENABLED (Op(0) /\ x' = 2)
R8EnCompiledBug1 == R8Apply(LAMBDA a : ENABLED (x' = 2 /\ a), x = 1)'
R8EnCompiledBug2 == R8Apply(LAMBDA a : ENABLED (a /\ x' = 2), x = 1)'
R8ClsEnLeak1 ==
    LET q == (x = 0)
        F(u) == q
    IN q /\ R8ApplyHO(F)'
R8LazyCapCls ==
    LET q == (x = 0)
        F(u) == q
        h == F(0)
    IN q /\ (ENABLED (h /\ x' = 2))'

InitR8 == x = 0 /\ y = 0
NextR8 ==
    \/ (x = 0 /\ x' = 1 /\ y' = 0 /\ R8EnCompiledBug1 /\ R8EnCompiledBug2 /\ ~R8ClsEnLeak1 /\ ~R8LazyCapCls)
    \/ (x = 1 /\ x' = 0 /\ y' = 0)
PropR8 == [][(x = 0 /\ x' = 1) => (R8EnCompiledBug1 /\ R8EnCompiledBug2 /\ ~R8ClsEnLeak1 /\ ~R8LazyCapCls)]_<<x, y>>
InvR8 ==
    /\ x \in {0, 1}
    /\ y = 0
    /\ {Nat} = {Nat}
    /\ Cardinality({Nat}) = 1
    /\ Nat \in {Nat}
    /\ 1 \in UNION {Nat}
    /\ [k \in {Nat} |-> 1][Nat] = 1
    /\ ~({Nat} = {Int})
    /\ ~IsFiniteSet(Nat)
    /\ ~IsFiniteSet(Int)
    /\ ~IsFiniteSet(STRING)
    /\ ~IsFiniteSet({} \X Nat)
    /\ ~IsFiniteSet(SUBSET Nat)
    /\ ~IsFiniteSet(Seq({1}))
    /\ ~IsFiniteSet(Nat \cup {1})
    /\ ~IsFiniteSet([Nat -> {1}])
    /\ ~IsFiniteSet([{} -> Nat])
    /\ ~IsFiniteSet(Nat \ {1})
    /\ IsFiniteSet({1} \ Nat)
    /\ IsFiniteSet(Nat \cap {1})
    /\ LET f == [a |-> 1, b |-> 2]
       IN /\ [k \in {j \in DOMAIN f : j = "a"} |-> f[k] + 10] = [a |-> 11]
          /\ {f[k] : k \in {j \in DOMAIN f : j = "b"}} = {2}

InitR8Constr == x = 0 /\ y \in {0, 1}
NextR8Constr == x < 2 /\ x' = x + 1 /\ y' = y
NextR8NoDl == (x = 0 /\ x' = 1 /\ y' = 0) \/ (x = 1 /\ x' = 2 /\ y' = 0)
R8ConstrY0 == y = 0
R8ConstrXlt2 == x < 2
R8ActConstrXlt2 == x' < 2
R8InvY0 == y = 0
R8InvXlt2 == x < 2
R8PropXlt2 == [][x' < 2]_<<x, y>>

ErrR8FiltLazyPred ==
    LET p == Assert(FALSE, "pred_lazy")
        b == 1 \div 0
        f == [a |-> 1, b |-> 2]
    IN [k \in {j \in DOMAIN f : (j = "a") \/ p} |-> b] = <<>>
ErrR8FiltLazyBody ==
    LET t == Assert(FALSE, "body_first")
        f == [a |-> 1, b |-> 2]
        g == [a |-> 1]
    IN [k \in {j \in DOMAIN f : g[j] = 1} |-> t] = <<>>
ErrR8FiltSetMapLazyBody ==
    LET t == Assert(FALSE, "map_body_first")
        f == [a |-> 1, b |-> 2]
        g == [a |-> 1]
    IN {t : k \in {j \in DOMAIN f : g[j] = 1}} = {}
ErrR8IsFinNatCapStr == IsFiniteSet(Nat \cap STRING)
ErrR8IsFinNatDiffInt == IsFiniteSet(Nat \ Int)
ErrR8SetNatScalar == {Nat, 1} = {Nat, 1}
ErrR8ChooseNat == (CHOOSE n \in Nat : n = 5) = 5

InitR9 == x = 0 /\ y = 0
NextR9 == (x = 0 /\ x' = 1 /\ y' = 0) \/ (x = 1 /\ x' = 0 /\ y' = 0)
PropR9BoxInvCyc == [](LET RECURSIVE a, b  a == IF TRUE THEN b ELSE TRUE  b == IF FALSE THEN a ELSE (x >= 0) IN a)
PropR9BoxActCyc == [][LET RECURSIVE a, b  a == IF TRUE THEN b ELSE TRUE  b == IF FALSE THEN a ELSE (x' \in {0, 1} /\ y' = 0) IN a]_<<x, y>>
R9Apply2(F(_, _), a, b) == F(a, b)
R9Apply1(F(_), a) == F(a)
R9Neg(b) == ~b
InvR9 ==
    /\ x \in {0, 1}
    /\ y = 0
    /\ SortSeq(<<2, 1>>, <) = <<1, 2>>
    /\ SortSeq(<<1, 2>>, >) = <<2, 1>>
    /\ R9Apply2(+, 2, 3) = 5
    /\ R9Apply2(-, 5, 2) = 3
    /\ R9Apply2(\o, <<1>>, <<2>>) = <<1, 2>>
    /\ R9Apply1(~, FALSE)
    /\ SelectSeq(<<TRUE, FALSE>>, R9Neg) = <<FALSE>>
    /\ {s \in SUBSET {1, 2} : s # {}} = {{1}, {2}, {1, 2}}
    /\ {1} \in {s \in SUBSET {1, 2} : s # {}}
    /\ [k \in {"b"} \cup DOMAIN [a |-> 1] |-> IF k = "b" THEN 9 ELSE [a |-> 1][k]]["b"] = 9
ErrR9FuncWithKeyFirst == [k \in {1 \div 0} \cup DOMAIN 42 |-> IF k = (1 \div 0) THEN 0 ELSE 42[k]] = <<>>

SymR9Init == x \in SymSet /\ y = 0
SymR9Flip == x' \in SymSet /\ x' # x /\ y' = 0
SymR9Spec == SymR9Init /\ [][SymR9Flip]_<<x, y>> /\ WF_<<x, y>>(SymR9Flip)
SymR9Prop == WF_<<x, y>>(SymR9Flip)
=============================================================================
