---- MODULE F6_Iter17j_BadExceptWireFoldBig ----
EXTENDS Integers
VARIABLES x, f
Init == x \in {0, 1} /\ f = [k \in 1..5000000 |-> [[j \in 1..5000000 |-> j] EXCEPT ![2][1] = 99][k]]
Next == x' = 1 - x /\ f' = [k \in 1..5000000 |-> k]
====
