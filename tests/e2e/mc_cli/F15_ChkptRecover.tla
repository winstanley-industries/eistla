---- MODULE F15_ChkptRecover ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next ==
    \/ (x = 0 /\ x' \in {10, 20})
    \/ (x = 10 /\ x' = 11)
    \/ (x = 20 /\ x' = 20)
Safe == x /= 11
====
