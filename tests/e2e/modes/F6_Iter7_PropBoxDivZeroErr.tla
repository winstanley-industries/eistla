---- MODULE F6_Iter7_PropBoxDivZeroErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][1 \div 0 = 1]_x
====
