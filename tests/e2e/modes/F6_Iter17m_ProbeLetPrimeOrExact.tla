---- MODULE F6_Iter17m_ProbeLetPrimeOrExact ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET a == x
    IN (x' = 1 /\ a' = 1) \/ (x' = 2 /\ a' = 2)
====
