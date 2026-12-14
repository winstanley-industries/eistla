---- MODULE F6_Iter5cExStrThenTupErr ----
EXTENDS Integers, Sequences
ASSUME
    LET f == [<<a, b>> \in ({"a", "c"} \X {"b"}) |-> a \o b]
        g == [f EXCEPT !["ab"] = "xy", ![<<"c", "b">>] = "zw"]
    IN g["ab"] = "xy"
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
