---- MODULE F6_Iter5bFinFuncExStrNoopErr ----
EXTENDS Integers, Sequences
ASSUME LET f == [<<a, b>> \in ({"a"} \X {"b"}) |-> a \o b]
           g == [f EXCEPT !["ab"] = "xy"]
       IN g[<<"a", "b">>] = "ab"
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
