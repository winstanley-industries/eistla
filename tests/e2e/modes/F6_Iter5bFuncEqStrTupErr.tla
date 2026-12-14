---- MODULE F6_Iter5bFuncEqStrTupErr ----
EXTENDS Integers, Sequences
ASSUME [s \in {"ab"} |-> 1] = [<<a, b>> \in ({"a"} \X {"b"}) |-> 1]
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
