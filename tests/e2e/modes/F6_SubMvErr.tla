---- MODULE F6_SubMvErr ----
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \in SUBSET {1})
====
