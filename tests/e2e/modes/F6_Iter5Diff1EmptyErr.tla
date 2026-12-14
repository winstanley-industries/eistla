---- MODULE F6_Iter5Diff1EmptyErr ----
EXTENDS Integers
ASSUME (1 \ {}) = {}
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
