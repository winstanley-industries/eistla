---- MODULE F6_Iter17f_UnchangedEnabledInitSmall ----
EXTENDS Integers
VARIABLES x, y, f
Init == x = 0 /\ ENABLED (UNCHANGED x) /\ y = 0 /\ f = [k \in 1..4 |-> ENABLED (UNCHANGED x)]
Next == x' \in {0, 1} /\ y' = 1 - y /\ UNCHANGED f
====
