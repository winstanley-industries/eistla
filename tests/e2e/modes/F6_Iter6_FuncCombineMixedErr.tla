---- MODULE F6_Iter6_FuncCombineMixedErr ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x
ASSUME LET f == [s \in {"ab"} |-> 1] g == [<<a, b>> \in ({"a", "c"} \X {"b"}) |-> 2] IN Cardinality(DOMAIN (f @@ g)) = 2
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
