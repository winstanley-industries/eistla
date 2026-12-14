---- MODULE F6_Iter10_ExcEmptyFuncStr ----
VARIABLE x
Init == x = [[y \in {} |-> 0] EXCEPT !["a"] = 1]
Next == x' = x
====
