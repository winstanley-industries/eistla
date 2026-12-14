---- MODULE F6_Iter9_SFFalsePlain ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == SF_x(FALSE)
====
