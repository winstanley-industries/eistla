---- MODULE F6_Iter5cSetTupStrErr ----
EXTENDS Integers, Sequences
ASSUME {<<"c", "b">>, "ab"} = {<<"c", "b">>, "ab"}
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
