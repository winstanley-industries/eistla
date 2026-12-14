---- MODULE F6_Iter17k_ProbeA2ExceptAtTypeErrBig ----
EXTENDS Integers
VARIABLES x, f
Init == x = 4 /\ f = [k \in 1..5000000 |-> LET v2 == [j \in 1..5000000 |-> IF j = 2 THEN (k = "a") ELSE k] v3 == [v2 EXCEPT ![2] = @] IN v3[1]]
Next == x' = f[1] /\ f' = f
====
