---- MODULE F6_Iter17_ActForall5M ----
EXTENDS Naturals
VARIABLE x

Init == x = 0

Next ==
    \/ (x = 0 /\ \A k \in 1..5000000 : k > 0 /\ x' = 1)
    \/ (x = 1 /\ \A k \in 1..3000 : k > 0 /\ x' = 1)
====
