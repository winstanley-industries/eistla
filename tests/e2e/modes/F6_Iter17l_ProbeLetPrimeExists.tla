---- MODULE F6_Iter17l_ProbeLetPrimeExists ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET B == \E v \in {1, 2} : x' = v
    IN B
====
