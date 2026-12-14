---- MODULE F6_Iter10_ExcEmptyFuncField ----
VARIABLE x
Init == x = [[y \in {} |-> 0] EXCEPT !.a = 1]
Next == x' = x
====
