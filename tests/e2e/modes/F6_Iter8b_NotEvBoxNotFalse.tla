---- MODULE F6_Iter8b_NotEvBoxNotFalse ----
VARIABLE x
Init == x = 1
Next == x' = 2
Prop == ~(<>[][~FALSE]_x)
====
