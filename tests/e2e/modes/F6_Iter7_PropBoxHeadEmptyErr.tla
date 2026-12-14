---- MODULE F6_Iter7_PropBoxHeadEmptyErr ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Prop == [][Head(<<>>) = 1]_x
====
