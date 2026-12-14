---- MODULE F6_Iter10_ExtModDiffDir ----
EXTENDS F6_Iter10_ExtModOther
VARIABLE x
Init == x = ExtVal
Next == x' = x
Inv == x = 42
====
