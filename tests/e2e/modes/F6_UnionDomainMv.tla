---- MODULE F6_UnionDomainMv ----
EXTENDS Integers
CONSTANT mv
VARIABLE x
f == [i \in {1, 2} |-> i]
Init == x = 0
Next == UNCHANGED x
Inv == mv \in (DOMAIN f \cup {"a"})
====
