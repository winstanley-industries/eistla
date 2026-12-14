---- MODULE F6_Iter8b_BoxStrSeq2 ----
VARIABLE x
Init == x = <<"a", "b">>
Next == x' = "ab"
Prop == [][FALSE]_x
====
