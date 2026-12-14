---- MODULE F6_Iter17m_OpArgExprActionCompose ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Op(a, b) == (x < 2 /\ x' = x + 1) \cdot (x' = 2 /\ a = 2 /\ b)

Next ==
    LET t == x + 1
    IN Op(t, x = 1)
====
