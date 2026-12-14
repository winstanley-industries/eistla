---- MODULE F6_Iter9_WFFalseAndPrime ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == WF_x(FALSE /\ x' = 2)
====
