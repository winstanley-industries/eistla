---- MODULE F6_Iter17e_LetBindStateVarPrimeBig ----
EXTENDS Naturals
VARIABLES x, f

Init == x = 1 /\ f = [k \in 1..5000000 |-> LET v == x IN IF v = 1 THEN 1 ELSE 2]
Next == x' \in {0, 1} /\ f' = [k \in 1..5000000 |-> LET v == x IN IF v' = 1 THEN 1 ELSE 2]
====
