---- MODULE F6_Iter17m_ProbeLetPrimeExistsExact ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET a == x
    IN \E v \in {1, 2} : x' = v /\ a' = v
====
