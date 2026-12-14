---- MODULE F6_Iter11_ExternModTransitive ----
EXTENDS F6_Iter11_ExtTrans
VARIABLE x
Init == x = ExtVal
Next == x' = x
Inv == x = 42
====
