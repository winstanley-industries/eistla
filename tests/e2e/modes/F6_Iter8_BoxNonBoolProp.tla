---- MODULE F6_Iter8_BoxNonBoolProp ----
VARIABLE x
Init == x = 0
Next == x' = 1
Prop == [][42]_x
====
