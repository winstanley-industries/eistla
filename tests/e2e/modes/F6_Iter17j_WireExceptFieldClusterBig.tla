---- MODULE F6_Iter17j_WireExceptFieldClusterBig ----
EXTENDS Integers
VARIABLES x, f
Init == x = 0 /\ f = [[k \in 1..5000000 |-> k] EXCEPT !.foo = 99]
Next == x' = f[1] /\ f' = f
====
