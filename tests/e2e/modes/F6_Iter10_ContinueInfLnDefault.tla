---- MODULE F6_Iter10_ContinueInfLnDefault ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x + 1
Inv == x # 1
Live == <>(x = -1)
====
