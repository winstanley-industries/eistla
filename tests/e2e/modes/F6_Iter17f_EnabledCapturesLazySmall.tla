---- MODULE F6_Iter17f_EnabledCapturesLazySmall ----
EXTENDS Integers
VARIABLES x, f
Act == f' = f /\ x' = x
Init == x = 0 /\ f = [k \in 1..4 |-> ENABLED Act]
Next == UNCHANGED <<x, f>>
====
