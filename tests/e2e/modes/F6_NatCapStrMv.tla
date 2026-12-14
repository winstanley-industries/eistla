---- MODULE F6_NatCapStrMv ----
EXTENDS Integers
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \in (Nat \cap {"a"}))
====
