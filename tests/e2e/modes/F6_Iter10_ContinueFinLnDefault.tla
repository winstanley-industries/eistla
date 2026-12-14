---- MODULE F6_Iter10_ContinueFinLnDefault ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == IF x < 3 THEN x' = x + 1 ELSE x' = x
Inv == x < 2
Live == <>(x = -1)
====
