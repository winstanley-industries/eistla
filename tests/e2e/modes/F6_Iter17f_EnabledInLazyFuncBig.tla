---- MODULE F6_Iter17f_EnabledInLazyFuncBig ----
EXTENDS Integers
VARIABLES x, f
Act == x = 0 /\ x' = 1
Init == x = 0 /\ f = [k \in 1..2000000 |-> IF ENABLED Act THEN 1 ELSE 0]
Next == x' \in {0, 1} /\ f' = [k \in 1..2000000 |-> IF ENABLED Act THEN 1 ELSE 0]
====
