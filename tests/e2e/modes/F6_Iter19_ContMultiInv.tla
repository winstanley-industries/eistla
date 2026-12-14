---- MODULE F6_Iter19_ContMultiInv ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)
Inv1 == x = 0
Inv2 == x = 0 \/ (1 \div 0 = 0)
====
