---- MODULE F6_Iter17m_ActionComposeLetCurPrime ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET t == x
    IN (x < 2 /\ x' = x + 1) \cdot (x' = x + 1 /\ t' = x' /\ t = x)
====
