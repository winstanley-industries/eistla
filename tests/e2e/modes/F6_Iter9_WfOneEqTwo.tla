---- MODULE F6_Iter9_WfOneEqTwo ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == WF_x(1 = 2)
====
