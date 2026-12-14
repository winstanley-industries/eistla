---- MODULE F6_Iter17l_ProbeActionComposeLetPrime ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET B == (x' = x + 1 \/ x' = x + 2)
    IN (x < 3 /\ x' = x + 1) \cdot B
====
