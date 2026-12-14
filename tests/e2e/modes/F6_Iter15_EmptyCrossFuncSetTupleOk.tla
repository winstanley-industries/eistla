---- MODULE F6_Iter15_EmptyCrossFuncSetTupleOk ----
EXTENDS Naturals
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

Inv ==
    /\ ~([s \in 1..5000000 |-> <<1, 2>>] \in [1..5000000 -> ({} \X Nat)])
    /\ x \in 0..1
====
