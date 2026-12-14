---- MODULE F6_Iter17l_IntEqIfMixedErr ----
EXTENDS Integers
VARIABLES x, A
Init ==
    /\ x = 1
    /\ A = {k \in 1..5 : (k = 1) \/ (1 = IF k = 2 THEN "a" ELSE 2)}
Next ==
    /\ x' = x
    /\ IF 2 \in A THEN A' = A ELSE A' = A
====
