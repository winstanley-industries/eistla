---- MODULE F6_Iter10_ExcEmptyFuncState ----
VARIABLE f
Init == f = [y \in {} |-> 0]
Next == f' = [f EXCEPT !["a"] = 1, !.b = 2, ![1] = 3]
====
