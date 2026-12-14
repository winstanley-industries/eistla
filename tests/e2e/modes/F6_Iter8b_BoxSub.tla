---- MODULE F6_Iter8b_BoxSub ----
VARIABLE x
Init == x = 1
Next == x' = "a" \/ x' = 1
Prop == [][FALSE]_x
====
