---- MODULE F6_UnionHeteroMv ----
EXTENDS Integers
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \in ({1, 2} \cup {"a"}))
====
