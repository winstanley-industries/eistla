---- MODULE F6_Iter10_AppEmptyFuncStr ----
VARIABLE x
Init == x = [y \in {} |-> 0]["a"]
Next == x' = x
====
