---- MODULE F6_Iter8b_NegBoxEvAngle ----
VARIABLE x
Init == x = 1
Next == x' = "a"
Prop == ~([]<><<FALSE>>_x)
====
