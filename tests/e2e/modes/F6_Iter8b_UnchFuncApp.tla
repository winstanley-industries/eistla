---- MODULE F6_Iter8b_UnchFuncApp ----
VARIABLE x, f
Init == x = 1 /\ f = [k \in {1} |-> 1]
Next == x' = 2 /\ f' = [k \in {1} |-> "a"] /\ UNCHANGED f[1]
====
