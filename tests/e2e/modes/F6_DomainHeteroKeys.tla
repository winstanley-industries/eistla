---- MODULE F6_DomainHeteroKeys ----
EXTENDS Integers, FiniteSets
VARIABLE x
Init == x = [t \in {<<1, 2>>, <<1, "a">>} |-> 1]
Next == UNCHANGED x
Inv == Cardinality(DOMAIN x) = 2
====
