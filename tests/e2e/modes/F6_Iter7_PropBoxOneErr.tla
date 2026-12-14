---- MODULE F6_Iter7_PropBoxOneErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][1]_x
====
