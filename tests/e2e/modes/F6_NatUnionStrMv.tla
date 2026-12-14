---- MODULE F6_NatUnionStrMv ----
EXTENDS Integers
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \in (Nat \cup {"a"}))
====
