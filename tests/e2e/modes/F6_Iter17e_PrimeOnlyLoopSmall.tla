---- MODULE F6_Iter17e_PrimeOnlyLoopSmall ----
EXTENDS Naturals
VARIABLES x, f

Init == x = 1 /\ f = [k \in 1..3 |-> IF k = 1 THEN x ELSE k]
Next == x' = 3 - x /\ f' = [k \in 1..3 |-> IF k = 1 THEN x' ELSE k]
====
