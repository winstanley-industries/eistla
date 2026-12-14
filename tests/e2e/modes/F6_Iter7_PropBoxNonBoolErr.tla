---- MODULE F6_Iter7_PropBoxNonBoolErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][42]_x
====
