---- MODULE F6_Iter11_StrSetEqEmptyFuncFwd ----
VARIABLE x
Init == x = ({[y \in {} |-> 0]} = {""})
Next == x' = x
====
