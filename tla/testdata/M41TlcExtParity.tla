---- MODULE M41TlcExtParity ----
EXTENDS Naturals, Sequences, TLC, TLCExt
CONSTANT Atoms
VARIABLE x, a, r

Fact[n \in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Perms == Permutations(Atoms)

Init ==
    /\ x = 0
    /\ a \in Atoms
    /\ r = RandomElement({1, 2})

StepOne == x < 2 /\ x' = x + 1 /\ UNCHANGED <<a, r>>
TwoStep == StepOne \cdot StepOne

Next ==
    \/ (x < 2 /\ Len(Trace) <= 3 /\ x' = x + 1 /\ a' = a /\ r' = RandomElement({1, 2}))
    \/ (x = 0 /\ Len(Trace) <= 3 /\ TwoStep)

TypeOK == x \in 0..2 /\ a \in Atoms /\ r \in {1, 2}
Term == x = 2
InvBelowTwo == x < 2
PostOk == TLCGet("distinct") >= 3
AliasView == [x |-> x, f4 |-> Fact[4], r |-> r, tlen |-> Len(Trace)]
====
