---- MODULE F6_Iter5cFuncSelfEqErr ----
EXTENDS Integers, Sequences
ASSUME
    LET f == [<<a, b>> \in ({"a", "c"} \X {"b"}) |-> a \o b]
        g == [f EXCEPT !["ab"] = "xy"]
    IN g = g
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
