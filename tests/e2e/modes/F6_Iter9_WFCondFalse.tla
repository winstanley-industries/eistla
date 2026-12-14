---- MODULE F6_Iter9_WFCondFalse ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == WF_x(x = 2 /\ x' = 3)
====
