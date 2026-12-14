---- MODULE F6_Iter10_ContDeadInv ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Inv == x < 1
====
