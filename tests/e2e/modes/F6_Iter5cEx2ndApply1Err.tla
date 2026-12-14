---- MODULE F6_Iter5cEx2ndApply1Err ----
EXTENDS Integers, Sequences
ASSUME
    LET f == [<<a, b>> \in ({"a", "c"} \X {"b"}) |-> a \o b]
        g == [f EXCEPT !["cb"] = "zw"]
    IN g[<<"a", "b">>] = "ab"
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
