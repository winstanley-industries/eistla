---- MODULE f09_t1_tlceval ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next ==
    IF x = 0
    THEN x' = 1
    ELSE UNCHANGED x

Inv ==
    /\ TLCEval({k \in 1..5 : k > 2}) = {3, 4, 5}
    /\ TLCEval([i \in 1..3 |-> i * 2])[3] = 6
    /\ TLCSet(2, 0)
    /\ TLCEval({k \in 1..4 : TLCSet(2, TLCGet(2) + 1) /\ k > 0}) = {1, 2, 3, 4}
    /\ TLCGet(2) = 4
====
