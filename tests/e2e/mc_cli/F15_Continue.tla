---- MODULE F15_Continue ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next ==
    \/ (x = 0 /\ x' \in {1, 3})
    \/ (x = 1 /\ x' = 2)
    \/ (x = 2 /\ x' = 2)
    \/ (x = 3 /\ x' = 4)
    \/ (x = 4 /\ x' = 4)
Safe == x /= 1
====
