---- MODULE F6_Iter17m_ActionComposeLetMidCur ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    LET t == x + 1
    IN (x < 2 /\ x' = x + 1) \cdot (x' = 2 /\ t = 2)
====
