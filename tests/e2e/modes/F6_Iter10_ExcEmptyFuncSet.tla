---- MODULE F6_Iter10_ExcEmptyFuncSet ----
VARIABLE f
Init == f \in [{} -> {1}]
Next == f' = [f EXCEPT !["a"] = 2]
====
