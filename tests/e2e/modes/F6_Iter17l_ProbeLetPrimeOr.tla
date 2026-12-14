---- MODULE F6_Iter17l_ProbeLetPrimeOr ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET B == x' = 1 \/ x' = 2
    IN B
====
