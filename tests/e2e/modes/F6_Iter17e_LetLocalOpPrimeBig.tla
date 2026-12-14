---- MODULE F6_Iter17e_LetLocalOpPrimeBig ----
EXTENDS Naturals
VARIABLES x, f

Init == x = 1 /\ f = [k \in 1..5000000 |-> 1]
Next == x' \in {0, 1} /\ f' = [k \in 1..5000000 |-> LET L(a) == a' IN IF L(x) = 1 THEN 1 ELSE 2]
====
