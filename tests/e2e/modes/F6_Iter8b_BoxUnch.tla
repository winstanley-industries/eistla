---- MODULE F6_Iter8b_BoxUnch ----
VARIABLE x
Init == x = 1
Next == x' = "a" \/ x' = 1
Prop == [][UNCHANGED x]_x
====
