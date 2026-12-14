---- MODULE F6_UnionNatStrErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == 5 \in (Nat \cup {"a"})
====
