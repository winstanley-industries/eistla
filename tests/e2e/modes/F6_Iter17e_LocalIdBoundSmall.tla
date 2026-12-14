---- MODULE F6_Iter17e_LocalIdBoundSmall ----
EXTENDS Naturals
VARIABLES x, f

Init == x = 1 /\ f = [k \in 1..3 |-> k]
Next == \E u \in {1} : x' = 3 - x /\ f' = [k \in 1..3 |-> k]
====
