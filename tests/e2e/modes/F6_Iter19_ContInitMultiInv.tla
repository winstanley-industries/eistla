---- MODULE F6_Iter19_ContInitMultiInv ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Inv1 == x = 1
Inv2 == x = 0 /\ (1 \div 0 = 0)
====
