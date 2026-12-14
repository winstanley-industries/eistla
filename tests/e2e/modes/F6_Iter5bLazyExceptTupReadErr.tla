---- MODULE F6_Iter5bLazyExceptTupReadErr ----
EXTENDS Integers, Sequences
ASSUME LET f[<<a, b>> \in (STRING \X {"b"})] == a \o b
           g == [f EXCEPT !["ab"] = "xy"]
       IN g[<<"a", "b">>] = "ab"
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
