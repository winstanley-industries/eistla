---- MODULE F6_Iter11_FuncWithoutEmptySeq ----
EXTENDS Integers
VARIABLES f, g
Init == f = <<>> /\ g = <<>>
Next ==
    /\ f' = [[k \in DOMAIN f \ {"a"} |-> f[k]] EXCEPT !["b"] = 2]
    /\ g' = [[k \in DOMAIN g \ {} |-> g[k]] EXCEPT !["b"] = 2]
Inv == DOMAIN f = {} /\ DOMAIN g = {}
====
