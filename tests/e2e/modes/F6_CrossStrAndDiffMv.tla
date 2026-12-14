---- MODULE F6_CrossStrAndDiffMv ----
EXTENDS Integers, FiniteSets
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv ==
    /\ ~("a" \in ({1} \X {2}))
    /\ ~(mv \in (({1} \X {2}) \cap {"a"}))
    /\ Cardinality(({1} \X {2}) \cap {"a"}) = 0
    /\ ~(mv \in (({1} \X {2}) \ {"a"}))
    /\ ~(mv \in (([{1} -> {2}]) \ {"a"}))
    /\ ~(mv \in ([a : {1}] \ {"a"}))
====
