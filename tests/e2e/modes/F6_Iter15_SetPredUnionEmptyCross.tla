---- MODULE F6_Iter15_SetPredUnionEmptyCross ----
EXTENDS Naturals, FiniteSets
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

Inv ==
    LET S1 == {s \in (1..5000000) \cup ({} \X Nat) : s = 1}
        S2 == {s \in ({} \X Nat) \cup (1..3) : s = 1}
    IN /\ S1 = {1}
       /\ S2 = {1}
       /\ S1 = S2
       /\ Cardinality(({} \X Nat) \cup (1..3)) = 3
       /\ ({} \X Nat) = {}
       /\ x \in 0..1
====
