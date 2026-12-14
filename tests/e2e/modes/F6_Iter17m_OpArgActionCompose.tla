---- MODULE F6_Iter17m_OpArgActionCompose ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Op(a) == (x < 2 /\ x' = x + 1) \cdot (x' = 2 /\ a' = 2)

Next == Op(x)
====
