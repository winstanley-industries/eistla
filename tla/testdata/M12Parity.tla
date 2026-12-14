Prose preamble before module? Yes! PlusCal ; --- ===
---- CONFIG IgnoredConfig ----
INIT NoSuchInit
=====
---- MODULE M12Parity ----
EXTENDS Naturals
CONSTANT Lim
VARIABLE x

ASSUME RootAsm == Lim \in 2..5
AXIOM RootAx == FALSE
THEOREM RootThm == 1 + 1 = 2
  <1>1. DEFINE d == 2
  <1> QED BY DEF d
THEOREM PlusProof == 1 = 1
  <+>. QED
THEOREM PlusNest == 1 = 1
  <+>. 1 = 1
  <*>. QED
THEOREM UnbThm == \A u : u = u
THEOREM SeqThm == ASSUME NEW u \in Nat PROVE u = u

----

---- MODULE InFileSub ----
EXTENDS Naturals
Base == Lim + 10
Double(v) == v * 2 + Base
====

---- MODULE SubUninst ----
EXTENDS Naturals
ASSUME 1 = 2
SubOp == 1 + 2
====

I == INSTANCE Integers
R == INSTANCE Reals
S == INSTANCE M12ParitySub WITH K <- Lim
SubInst == INSTANCE InFileSub

TupFn[<<a, b>> \in {<<1, 2>>}] == a * b
MultiFn[a \in {1, 2}, b \in {3}] == a + b
CtorFn == [<<a, b>> \in {<<1, 2>>} |-> a * b]
Rec == [k \in {"LEMMA", "PROPOSITION", "COROLLARY"} |->
    IF k = "LEMMA" THEN 1 ELSE IF k = "PROPOSITION" THEN 2 ELSE 3]

Fact[n \in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Even[n \in Nat] == n * 2

NestedRec[i \in 0..3] ==
    [j \in 0..3 |->
        IF j = 0
        THEN [k \in 0..i |-> IF k = 0 THEN i ELSE NestedRec[i][1] + 1]
        ELSE IF i = 0 THEN j ELSE NestedRec[i - 1][j] + 1]

Init ==
    /\ RootAsm
    /\ ~S!SubAsm => FALSE
    /\ x = 0

Next ==
    /\ x < Lim
    /\ x' = x + 1

Inv ==
    /\ Fact[x] \in Nat
    /\ Fact[3] = 6
    /\ Even[4] = 8
    /\ DOMAIN Fact = Nat
    /\ [Fact EXCEPT ![3] = 999][3] = 999
    /\ [Fact EXCEPT ![3] = 999][2] = 2
    /\ NestedRec[2][0][1] = 4
    /\ I!-.(5) + 5 = 0
    /\ R!-.(3) + 3 = 0
    /\ TupFn[<<1, 2>>] = 2
    /\ MultiFn[2, 3] = 5
    /\ MultiFn[<<2, 3>>] = 5
    /\ CtorFn[1, 2] = 2
    /\ LET N == INSTANCE Naturals
           L(p) == INSTANCE M12ParitySub WITH K <- x + p
       IN N!+(L(1)!Val(2), SubInst!Double(x)) >= 0
    /\ Rec.LEMMA = 1
    /\ Rec.PROPOSITION = 2
    /\ Rec.COROLLARY = 3
    /\ [Rec EXCEPT !.LEMMA = 9].LEMMA = 9
====
Trailing prose after module end ? ; --- ===
---- MODULE TrailingIgnored ----
Bad == ???
====
