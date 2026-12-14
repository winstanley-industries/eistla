---- MODULE F6_Iter9_WFFalse ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == WF_x(<<FALSE>>_x)
====
