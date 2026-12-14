---- MODULE F6_Iter17e_LetBindStateVarPrimeSmall ----
EXTENDS Naturals
VARIABLES x, f

Init == x = 1 /\ f = [k \in 1..3 |-> LET v == x IN IF v = 1 THEN 1 ELSE 2]
Next == x' \in {0, 1} /\ f' = [k \in 1..3 |-> LET v == x IN IF v' = 1 THEN 1 ELSE 2]
====
