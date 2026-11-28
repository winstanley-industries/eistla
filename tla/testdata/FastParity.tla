---------------------------- MODULE FastParity ----------------------------
(* Parity suite exercising subtle fast-codegen, lazy-LET, higher-order      *)
(* override, infinite-set, symmetry, and error-precedence semantics against *)
(* TLC 1.7.4 under both `--engine=rust` and `--engine=both`.                 *)
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

CONSTANT MSet, SymSet

VARIABLE x

DefaultSym == Permutations(SymSet)

InitZero == x = 0
NextStutter == x' = x
NextFlip == x' = 1 - x

----------------------------------------------------------------------------
\* C1: higher-order op taking LAMBDA in both invariant and next-state action.
CheckAll(P(_)) == \A y \in {1, 2} : P(y)
C1Next == x' = 1 - x /\ CheckAll(LAMBDA y : y > 0)
C1Inv == x \in {0, 1} /\ CheckAll(LAMBDA y : y > 0)

----------------------------------------------------------------------------
\* C2 + R1-M9: Infinite sets (Nat, Int, STRING).
InfSetPassInv ==
    /\ 0 \in ({0} \cup STRING)
    /\ 1 \in (Int \cap Nat)
    /\ ~(0 \in (Nat \ {0}))
    /\ 2 \in (Nat \ {0})
    /\ "a" \in (Nat \cup {"a"})
    /\ "b" \in (STRING \ {"a"})
    /\ ~("a" \in (STRING \ {"a"}))
    /\ "x" \in (STRING \cap {"x", "y"})
    /\ (-1 \in Int) /\ ~(-1 \in Nat)

InfCapInit == x = 0 /\ ("a" \in (Nat \cap STRING))
InfDiffInit == x = 0 /\ (0 \in (Nat \ STRING))

----------------------------------------------------------------------------
\* C3: Config override taking LAMBDA with action expression.
Wrap(F(_)) == FALSE
Apply(F(_)) == F(1)
C3Next == Wrap(LAMBDA a : x' = a)
C3Inv == x \in {0, 1}

----------------------------------------------------------------------------
\* R1-H4: Operator override inside wrapper.
Step == FALSE
MyStep == x' = 1 - x
Wrapper == Step
R1H4Next == Wrapper

----------------------------------------------------------------------------
\* H1: Action property [][Dummy(LAMBDA a : a = 1)]_x with config override.
Dummy(F(_)) == FALSE
ActA(F(_)) == F(x') \/ x' = x
H1Next == x < 1 /\ x' = 1
H1Prop == [][Dummy(LAMBDA a : a = 1)]_x

----------------------------------------------------------------------------
\* H2: Lazy unused / short-circuited arguments.
FooNext(t) == x' = 1
FooVal(t) == 1
FooIf(t) == IF x >= 0 THEN 1 ELSE t
FooAnd(t) == FALSE /\ (t = 1)
H2Next == LET t == 1 \div 0 IN x < 1 /\ FooNext(t) /\ x' = FooVal(t)
H2Inv == LET t == 1 \div 0 IN FooVal(t) = 1 /\ FooIf(t) = 1 /\ ~FooAnd(t)

----------------------------------------------------------------------------
\* R1-H3: Primed ENABLED inside LET.
R1H3StepFalse ==
    /\ x = 0
    /\ x' = 1
    /\ (LET y == x IN ENABLED (x' = y + 10))'
    /\ ~(LET y == x IN ENABLED (x' = 99 /\ x' = y))'
R1H3StepTrue ==
    /\ x = 0
    /\ x' = 99
    /\ (LET y == x IN ENABLED (x' = 99 /\ x' = y))'
R1H3Next == R1H3StepFalse \/ R1H3StepTrue \/ (x /= 0 /\ x' = x)

----------------------------------------------------------------------------
\* M3: Print in LET evaluated once.
M3Inv == LET p == Print("HIT_COMP", x) IN p + p = 2 * x

----------------------------------------------------------------------------
\* M5: Mutual LET RECURSIVE (direct calls and higher-order closure dispatch).
M5Inv ==
    LET RECURSIVE Even(_), Odd(_)
        Even(k) == IF k = 0 THEN TRUE ELSE Odd(k - 1)
        Odd(k)  == IF k = 0 THEN FALSE ELSE Even(k - 1)
    IN /\ Even(4) /\ ~Odd(4)
       /\ Odd(x) = (x = 1)
       /\ SelectSeq(<<0, 1, 2>>, Even) = <<0, 2>>

----------------------------------------------------------------------------
\* R1-C1: 65 distinct model values (m0..m64) with symmetry.
R1C1Init == x \in SymSet
R1C1Inv == x \in MSet /\ x \in SymSet

----------------------------------------------------------------------------
\* M1: Assert inside SelectSeq fires cleanly.
M1Next == x' = Len(SelectSeq(<<1>>, LAMBDA v : Assert(FALSE, "COND_BOOM")))

----------------------------------------------------------------------------
\* H3: Error-precedence guarantees (premature Assert must NOT fire).
H3aInit == x = 0 /\ x \in (DOMAIN 42 \cup {Assert(FALSE, "UNREACH_A")})
H3bInit == x = 0 /\ [k \in (DOMAIN 42 \cup {1}) |-> IF k = 1 THEN Assert(FALSE, "UNREACH_B") ELSE 42[k]][1] = 0
H3cInit ==
    LET f == [a \in {<<1>>, <<>>} |-> a]
    IN x = [k \in {y \in DOMAIN f : y[1] = 1} |-> Assert(FALSE, "UNREACH_C")][<<1>>]
WithOp(f, k, v) == [a \in DOMAIN f \cup {k} |-> IF a = k THEN v ELSE f[a]]
H3dInit == LET t == Assert(FALSE, "UNREACH_WITH") IN x = WithOp(42, t, "ok")

----------------------------------------------------------------------------
\* M4: DOMAIN 42 \ DOMAIN Assert(FALSE, "RHS_BOOM") evaluates LHS before RHS.
M4Init == x = (DOMAIN 42 \ DOMAIN Assert(FALSE, "RHS_BOOM"))

----------------------------------------------------------------------------
\* H4: Cyclic 0-ary operator override inside UNCHANGED fails cleanly (exit 75).
v2 == x
v1 == v2
H4CycNext == UNCHANGED v1

----------------------------------------------------------------------------
\* M2: Non-boolean SelectSeq/SortSeq callables at runtime vs empty short-circuit.
FortyTwo1(a) == 42
FortyTwo2(a, b) == 42
AddCmp(a, b) == a + b
M2aInit == x = 0 /\ SelectSeq(<<0>>, FortyTwo1) = <<>>
M2bInit == x = 0 /\ SortSeq(<<0, 1>>, FortyTwo2) = <<0, 1>>
M2EmptyInv == SelectSeq(<<>>, FortyTwo1) = <<>> /\ SortSeq(<<x>>, AddCmp) = <<0>>

----------------------------------------------------------------------------
\* R1-H5 & R1-M10: Non-enumerable infinite-set error checks.
R1H5Init == x = 0 /\ (Nat \in SUBSET Int)
R1M10CardInit == x = 0 /\ Cardinality({} \X Nat) = 0
R1M10FuncInit == x = 0 /\ ([Nat -> {}] = {})

----------------------------------------------------------------------------
\* R2: Lazy call planning, HO unused args, complete-cur/prime-eq order,
\*     filter-fusion non-bool preds, quantified liveness & property Assert.
R2ApplyHO(F(_), a) == F(a)
R2HOUnusedInv ==
    /\ R2ApplyHO(LAMBDA y : TRUE, 1 \div 0)
    /\ LET bad == 1 \div 0 IN R2ApplyHO(LAMBDA y : TRUE, bad)
    /\ LET G(y) == TRUE IN G(1 \div 0)

R2CondFirst(b, u) == IF b THEN 0 ELSE u
R2DirectCondInv == R2CondFirst(TRUE, Assert(FALSE, "UNREACH_COND")) = 0

R2LiveStep(rec) == x = rec.from /\ x' = rec.to
R2LiveNext == \E r \in {[from |-> 0, to |-> 1], [from |-> 1, to |-> 0]} : R2LiveStep(r)
R2LiveSpec ==
    /\ InitZero
    /\ [][R2LiveNext]_x
    /\ \A r \in {[from |-> 0, to |-> 1], [from |-> 1, to |-> 0]} : WF_x(R2LiveStep(r))
    /\ \A s \in SymSet : WF_x(x' = 1 - x /\ s = s)
R2LiveBoxAction == [][ \E r \in {[from |-> 0, to |-> 1], [from |-> 1, to |-> 0]} : R2LiveStep(r) ]_x
R2LiveReachOne == []<>(x = 1) /\ []<>(x = 0)
R2LiveFailProp == \A p \in {[target |-> 0], [target |-> 2]} : []<>(x = p.target)

R2PropAssert == Assert(FALSE, "PROP_ASSERT_BOOM")

R2EqX(a) == x = a
R2PrimeEqX(a) == x' = a
R2UnboundInit == IF R2EqX(Assert(FALSE, "UNREACH_INIT")) THEN x = 0 ELSE x = 1
R2UnboundNext == IF R2PrimeEqX(Assert(FALSE, "UNREACH_NEXT")) THEN x' = 1 ELSE x' = 1

R2FilterFuncNonBoolInit ==
    LET f == [a \in {1, 2} |-> IF a = 1 THEN TRUE ELSE 99]
    IN x = [k \in {y \in DOMAIN f : f[y]} |-> Assert(FALSE, "UNREACH_FNB")][1]

R2FilterSetMapNonBoolInit ==
    LET f == [a \in {1, 2} |-> IF a = 1 THEN TRUE ELSE 99]
    IN x \in {Assert(FALSE, "UNREACH_SMNB") : k \in {y \in DOMAIN f : f[y]}}

\* --- Remediation parity tests (Step 6) ---
R3NextFlip == x' = 1 - x
R3NextChoice == x' \in {0, 1}

R3OpSame(a) == a' = a
R3OpFlip(a) == a' = 1 - a
R3NextFlipOp == R3OpFlip(x)
R3PropFlip == [][R3OpFlip(x)]_x
R3PropSame == [][R3OpSame(x)]_x
R3ActFlipConstr == R3OpFlip(x)

R3Apply(Op(_), v) == Op(v)
R3ApplyNext == R3Apply(R3OpFlip, x)
R3ApplyLetNext == LET p == x IN p \in {0, 1} /\ R3Apply(R3OpFlip, p)
R3LetNext == LET p == x IN p = x /\ R3OpFlip(p)

R3Hold(z) == UNCHANGED z
R3PropHold == [][R3Hold(x)]_x

R3CondTrue(c, a) == IF c THEN a ELSE 0
R3CondNoOvHelper == R3CondTrue(TRUE, x)
R3NextCondPrimeNoOv == x' = 1 - x /\ R3CondNoOvHelper' = 1 - x

R3OvPick(u) == u
R3OvZero(u) == 0
R3OvTarget(u) == Assert(FALSE, "UNREACH_R3_OV")
R3OvHelper == R3OvTarget(x)
R3OvPrimeNext == x' \in {0, 1} /\ R3OvHelper' = 1 - x
R3OvInitLazy == x = R3OvPick(Assert(FALSE, "UNREACH_R3_OV_INIT"))

R3MutLetInv ==
    LET F(a) == a + x
        G(b) == F(b) * 2
        a0 == F(2)
        H(n) == n + a0
    IN G(3) + H(4) = (3 + x) * 2 + (4 + (2 + x))

R3Double(u) == u + u
R3CondDouble(c, u) == IF c THEN u + u ELSE 0
R3PrintMultiInv ==
    /\ (LET q == IF PrintT(<<"R3_LET_G", x>>) THEN 1 ELSE 1 IN q + q) = 2
    /\ R3Double(IF PrintT(<<"R3_DIRECT_F", x>>) THEN 3 ELSE 3) = 6
    /\ (LET r == IF PrintT(<<"R3_LET_APPLY", x>>) THEN 5 ELSE 5 IN R3Apply(R3Double, r)) = 10
    /\ R3Apply(R3Double, IF PrintT(<<"R3_HO_DIRECT", x>>) THEN 7 ELSE 7) = 14
    /\ R3CondDouble(TRUE, IF PrintT(<<"R3_COND_ARG", x>>) THEN 9 ELSE 9) = 18

R3FilterInvFCInit ==
    LET f == [a \in {1} |-> Nat]
    IN x = [k \in {y \in DOMAIN f : f[y] = {}} |-> k[1]][1]

R3FilterInvSMInit ==
    LET f == [a \in {1} |-> Nat]
    IN x \in {k[1] : k \in {y \in DOMAIN f : f[y] = {}}}

R3LazyConst == [k \in {<<{1}, SUBSET {1}>>} |-> k[1]]
R3LazyNestedPassInv ==
    /\ (SUBSET {1}) \in {{{}, {1}}}
    /\ <<SUBSET {1}>> \in {<<{{}, {1}}>>}
    /\ {<<{{}, {1}}>>, <<{1..2}>>, <<SUBSET {1}>>} = {<<{{}, {1}}>>, <<{{1, 2}}>>}
    /\ <<{1}, {{}, {1}}>> \in DOMAIN R3LazyConst
    /\ <<{1}, {{}, {1}}>> \in DOMAIN [k \in {<<{1}, SUBSET {x + 1}>>} |-> 1]
    /\ x = 0

R3InfFuncSetInFiniteInv == [Nat -> {}] \in {1..9, {}}
R3InitInvAssert == Assert(FALSE, "R3_INIT_INV_BOOM")
R3LetDirectNext == LET p == x IN p' = 1 - p
R3HoldNext == R3Hold(x)

R4InterleavedLetRecInv ==
    LET RECURSIVE Even1(_), Odd1(_)
        Even1(n) == IF n = 0 THEN TRUE ELSE Odd1(n - 1)
        x1 == Even1(4)
        Odd1(n) == IF n = 0 THEN FALSE ELSE Even1(n - 1)
        RECURSIVE Even2(_), Odd2(_)
        Even2(n) == IF n = 0 THEN 1 ELSE Odd2(n - 1)
        k2 == 1
        Odd2(n) == IF n = 0 THEN k2 ELSE Even2(n - 1)
        RECURSIVE Even3(_), Odd3(_)
        Even3(n) == IF n = 0 THEN 10 ELSE Odd3(n - 1)
        x3 == Even3(2)
        Odd3(n) == IF n = 0 THEN x3 ELSE Even3(n - 1)
    IN x1 /\ Even2(3) = 1 /\ Odd3(1) = 10 /\ Odd3(0) = 10

R4LetPrimeNext == LET q == x' IN q = 1 - x
R4TypeInv == x \in {0, 1}

R4ExceptLazyKeyInv ==
    /\ [[k \in {SUBSET {1}} |-> 1] EXCEPT ![{{}, {1}}] = 2][SUBSET {1}] = 2
    /\ [[k \in {{{}, {1}}} |-> 1] EXCEPT ![SUBSET {1}] = 2][{{}, {1}}] = 2

R4HoMemoCall(F(_), v) ==
    LET q == IF PrintT("R4_FOO") THEN F(v) ELSE 0
    IN q + q
R4Inc(v) == v + 1
R4HoLetMemoInv == R4HoMemoCall(R4Inc, x) = 2

R4EmptyDomFuncSetNatMemInv ==
    /\ <<>> \in [{} -> Nat]
    /\ ({} \X Nat) = {}

R4NatEqScalarInv == Nat = 1
R4FilterNatEqScalarInv ==
    LET f == [a \in {1} |-> Nat]
    IN Cardinality(DOMAIN [k \in {y \in DOMAIN f : f[y] = 1} |-> 1]) = 0
R4EmptyDomFuncSetNatFailsInv == [{} -> Nat] = {<<>>}

=============================================================================
