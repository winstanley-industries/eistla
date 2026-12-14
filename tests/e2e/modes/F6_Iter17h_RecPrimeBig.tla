---- MODULE F6_Iter17h_RecPrimeBig ----
EXTENDS Integers
VARIABLES x, f
RECURSIVE R(_, _)
R(k, v) == IF k <= 1 THEN v ELSE R(1, v)
Init == x \in {1, 2} /\ f = [k \in 1..5000000 |-> R(k, x)]
Next == \E nx \in {1, 2} : x' = nx /\ f' = [k \in 1..5000000 |-> R(k, x')]
====
