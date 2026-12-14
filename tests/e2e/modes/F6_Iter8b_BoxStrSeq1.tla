---- MODULE F6_Iter8b_BoxStrSeq1 ----
VARIABLE x
Init == x = "ab"
Next == x' = <<"a", "b">>
Prop == [][FALSE]_x
====
